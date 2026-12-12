"""python -m qa.run --predict  ·  выбор эпохи на части train, одна оценка на val."""

import argparse
import json
import math
import time
from pathlib import Path

import torch
import transformers
from transformers import (RobertaForQuestionAnswering, RobertaTokenizerFast,
                          get_linear_schedule_with_warmup, set_seed)

from baseline import NONE, ROOT, read_rows, save_answer
from qa.engine import calibrate, decide, metrics, predict, train_epoch
from qa.spans import DialogEncoder
from splits import SEED, clean_train, folds

MODEL = "ai-forever/ruRoberta-large"
REVISION = "5192d064ca6ac67c14c40e017ce41612e010f05f"


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def fit(args, validation, device, precision):
    set_seed(SEED)
    source = args.base or MODEL
    revision = {} if args.base else {"revision": REVISION}
    tokenizer = RobertaTokenizerFast.from_pretrained(source, trim_offsets=False, **revision)
    encoder = DialogEncoder(tokenizer, args.length)
    rows = clean_train(read_rows(args.data / "train.csv"), validation)
    fit_ids, hold_ids = next(folds(rows))
    fit_rows, hold_rows = [[rows[i] for i in indices] for indices in (fit_ids, hold_ids)]
    training, skipped = encoder.prepare(fit_rows, supervised=True)
    held, _ = encoder.prepare(hold_rows)
    if not training:
        raise ValueError("Нет обучающих окон")
    print(f"train={len(fit_rows)}, holdout={len(hold_rows)}, windows={len(training)}, "
          f"unaligned positives={skipped}", flush=True)

    model = RobertaForQuestionAnswering.from_pretrained(
        source, **revision, **({} if args.base else {"use_safetensors": False}),
    ).to(device)
    model.requires_grad_(True)
    if args.checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {parameters:,}", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01,
                                  fused=device.type == "cuda")
    steps = args.epochs * math.ceil(len(training) / (args.batch * args.accumulate))
    scheduler = get_linear_schedule_with_warmup(optimizer, round(0.06 * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=precision == torch.float16)
    run = dict(model=str(source), revision=revision.get("revision"), torch=str(torch.__version__),
               transformers=transformers.__version__, trainable=parameters, seed=SEED,
               gpu=torch.cuda.get_device_name() if device.type == "cuda" else None,
               precision=str(precision), epochs=args.epochs, length=args.length, batch=args.batch,
               accumulate=args.accumulate, lr=args.lr, checkpointing=args.checkpointing,
               train_rows=len(fit_rows), holdout_rows=len(hold_rows), train_windows=len(training),
               skipped_positives=skipped, train_dialogues=len({w.row for w in training}), history=[])
    best_score = -1
    for epoch in range(1, args.epochs + 1):
        begin = time.monotonic()
        loss = train_epoch(model, training, epoch, args.batch, args.accumulate,
                           optimizer, scheduler, scaler, device, precision)
        raw = predict(model, held, len(hold_rows), args.batch, device, precision)
        cutoffs = calibrate(hold_rows, raw)
        quality = metrics(hold_rows, decide(hold_rows, raw, cutoffs))
        record = dict(epoch=epoch, loss=loss, holdout=quality, cutoffs=cutoffs,
                      seconds=round(time.monotonic() - begin, 1))
        run["history"].append(record)
        print(f"epoch={epoch} loss={loss:.4f} holdout={quality['macro_f1']:.5f} "
              f"seconds={record['seconds']}", flush=True)
        if quality["macro_f1"] > best_score:
            best_score = quality["macro_f1"]
            run.update(best_epoch=epoch, cutoffs=cutoffs)
            model.save_pretrained(args.checkpoint, safe_serialization=True)
            tokenizer.save_pretrained(args.checkpoint)
        save_json(args.checkpoint / "run.json", run)


def run(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    precision = None
    if device.type == "cuda":
        # T4 поддерживает BF16 только через эмуляцию. На ней используем аппаратный FP16.
        native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
        precision = torch.bfloat16 if native_bf16 else torch.float16
    else:
        torch.set_num_threads(min(4, torch.get_num_threads()))
    print(f"device={device} precision={precision}", flush=True)
    validation = list(read_rows(args.data / "val.csv"))
    if not args.evaluate_only:
        fit(args, validation, device, precision)
    run = json.loads((args.checkpoint / "run.json").read_text(encoding="utf-8"))
    model = RobertaForQuestionAnswering.from_pretrained(args.checkpoint, local_files_only=True).to(device)
    tokenizer = RobertaTokenizerFast.from_pretrained(args.checkpoint, trim_offsets=False,
                                                    local_files_only=True)
    encoder = DialogEncoder(tokenizer, run["length"])

    def infer(rows):
        windows, _ = encoder.prepare(rows)
        raw = predict(model, windows, len(rows), args.batch, device, precision)
        return decide(rows, raw, run["cutoffs"])

    answers = infer(validation)
    run["val"] = metrics(validation, answers)
    print(json.dumps(run["val"], indent=2), flush=True)
    save_answer(validation, answers, args.output / "validation.csv")
    if args.predict:
        test = list(read_rows(args.data / "test.csv"))
        answers = infer(test)
        save_answer(test, answers, args.output / "answer.csv")
        run["test"] = dict(rows=len(test), predicted=sum(a != NONE for a in answers))
    save_json(args.output / "metrics.json", run)
    return run


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "models/qa_v2")
    parser.add_argument("--output", type=Path, default=ROOT / "submissions/v2")
    parser.add_argument("--base", type=Path, help="Локальная копия исходной RoBERTa")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--length", type=int, choices=range(128, 513, 8), default=256)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--accumulate", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--checkpointing", action="store_true", help="Экономить память GPU")
    parser.add_argument("--evaluate-only", action="store_true", help="Взять готовый checkpoint")
    parser.add_argument("--predict", action="store_true", help="Собрать answer.csv для test")
    args = parser.parse_args(argv)
    if min(args.epochs, args.batch, args.accumulate, args.lr) <= 0:
        parser.error("Параметры обучения должны быть положительными")
    return args


if __name__ == "__main__":
    run(arguments())
