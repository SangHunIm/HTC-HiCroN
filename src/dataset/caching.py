import json
import math
import shutil

from multiprocessing import Pool
from pathlib import Path

from tqdm import tqdm
from transformers import AutoTokenizer

from omegaconf import DictConfig
import hydra

# Training stage -> data file key
stages = {"TRAIN": "train_file",
          "VAL": "val_file",
          "TEST": "test_file"}


def list_chunk(lst, n):
    # Split a list into chunks of length n.
    return [lst[i:i + n] for i in range(0, len(lst), n)]


def job(i, cfg, lines, tokenizer):
    """Tokenizes the lines assigned to one worker and writes them to a temp file (multiprocessing unit)."""
    tmp_file = f"/tmp/tmp_for_cache/{str(i).zfill(3)}.tmp"
    f = Path(tmp_file).open("w")

    if i == 0:
        lines = tqdm(lines, desc=f"{i}-th worker")

    for line in lines:
        instance = json.loads(line)
        # Tokenize the document text (truncate to max length).
        input_ids = tokenizer(
            instance["text"],
            max_length=cfg.data.max_seq_length,
            truncation=True
        )["input_ids"]
        data = {
            "did": instance["did"],
            "input_ids": input_ids,
            "labels": instance["labels"],
        }
        f.write(f"{json.dumps(data, ensure_ascii=False)}\n")


def caching_mp(cfg):
    """Tokenizes one stage (TRAIN/VAL/TEST) of documents with multiprocessing and caches them as chunk files."""
    stage = cfg.stage
    num_workers = cfg.num_workers
    chunk_size = cfg.chunk_size
    encoder_name = cfg.model.encoder.pretrained_model_name_or_path
    cache_dir = Path(cfg.data.cache_dir, f"{cfg.dataset_name}-{encoder_name.split('/')[-1]}", stage)
    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"{cfg.dataset_name} caching at {cache_dir}")

    tmp_dir = Path("/tmp/tmp_for_cache")
    if not tmp_dir.exists():
        tmp_dir.mkdir()

    # Split the corpus across workers.
    print(f"{cfg.dataset_name} {stage.lower()} data loading...", end="")
    corpus = Path(cfg.data.data_dir, cfg.data[stages[stage]]).open().readlines()
    num_lines_per_proecess = math.ceil(len(corpus) / num_workers)
    chunked_corpus = list_chunk(corpus, num_lines_per_proecess)
    del corpus
    print("END")

    print(f"{encoder_name} tokenizer loading...", end="")
    tokenizer = AutoTokenizer.from_pretrained(encoder_name)
    print("END")

    jobs = [[i, cfg, chunk, tokenizer] for i, chunk in enumerate(chunked_corpus)]
    del chunked_corpus

    # Multiprocessing tokenization.
    p = Pool(num_workers)
    p.starmap(job, jobs)
    p.close()
    p.join()
    del jobs

    result = sorted(list(tmp_dir.iterdir()))

    # Merge the temp files into chunk files of chunk_size lines.
    print(f"Write preprocessed result to {cache_dir}... ")
    chunk_file_idx = 0
    current_chunk_file = (cache_dir / f"{str(chunk_file_idx).zfill(3)}.jsonl").open("w")
    i = 0
    for tmp in result:
        tmp_lines = tmp.open().readlines()
        for line in tqdm(tmp_lines, total=len(tmp_lines), desc=f"{tmp} write"):
            current_chunk_file.write(line)
            i += 1
            if i == chunk_size:
                current_chunk_file.flush()
                current_chunk_file.close()
                chunk_file_idx += 1
                current_chunk_file = (cache_dir / f"{str(chunk_file_idx).zfill(3)}.jsonl").open("w")
                i = 0

    shutil.rmtree(tmp_dir)
    print(f"{cfg.dataset_name} caching end")


@hydra.main(version_base="1.1", config_name="cache", config_path='../../config')
def main(cfg: DictConfig):
    # stage=ALL caches TRAIN/VAL/TEST in one go.
    if cfg.stage == "ALL":
        for stage in ["TRAIN", "VAL", "TEST"]:
            cfg.stage = stage
            caching_mp(cfg)
    else:
        caching_mp(cfg)


if __name__ == "__main__":
    main()
