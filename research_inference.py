"""Fixed MedQuAD research comparison. No prompt interface or decoded output."""
import collections, contextlib, hashlib, json, math, os, random, re, statistics
import sys, threading, time
from pathlib import Path
import psutil
from guardrails import guarded_answer

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                  HF_HUB_DISABLE_TELEMETRY="1", OMP_NUM_THREADS="4",
                  MKL_NUM_THREADS="4", TOKENIZERS_PARALLELISM="false")
R = Path("inference_reports")
V = Path(".venv-inference")
start = time.monotonic()
proc = psutil.Process()
deadline = start + 1800
peak = 0
minimum = psutil.virtual_memory().available >> 20
report = {"study": "Exploratory MedQuAD validation, seed 42", "rows": [],
          "start_available_mib": minimum, "status": "starting"}
dest = R / ("exploratory-" + time.strftime("%Y%m%d-%H%M%S") + ".json")


INPUT_SHA256 = {
    ".venv-inference/qwen/config.json": "18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45",
    ".venv-inference/qwen/generation_config.json": "e558847a8b4402616f1273797b015104dc266fe4b520056fca88823ba8f8ebe6",
    ".venv-inference/qwen/model.safetensors": "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
    ".venv-inference/qwen/tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    ".venv-inference/qwen/tokenizer_config.json": "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583",
    "validation.jsonl": "10128983ed889d9ae103f5a11a4ccfe5b39b6e2d9a052ac0020cb0d11f8dbdf5",
    "lora_adapter/adapter_config.json": "12b18e9736fedf4aaf80f54d454a4b47ff8d740161436c1e80767d74d1a120a8",
    "lora_adapter/adapter_model.safetensors": "1ff4a38c4bb8286b0aad828e236c5211ad1ada151629f4c98e3c307d40491205"
}


def watch():
    global minimum, peak
    while True:
        minimum = min(minimum, psutil.virtual_memory().available >> 20)
        peak = max(peak, proc.memory_info().rss >> 20)
        if minimum < 2048 or time.monotonic() >= deadline:
            print("RAM or time limit reached", minimum, flush=True)
            os._exit(124)
        time.sleep(.1)


def verify():
    if minimum < 6144 or Path(sys.prefix).resolve() != V.resolve():
        raise RuntimeError("Requires isolated environment and 6144 MiB available")
    audit = json.loads((R/"audit.json").read_text())["dependencies"]
    from importlib.metadata import distributions
    norm = lambda n: re.sub("[-_.]+", "-", n.lower())
    installed = {(norm(p.name), p.version) for p in distributions()}
    pins = Path(__file__).with_name("requirements-inference.txt").read_text().splitlines()
    if installed != {(norm(name), version) for name, version in
                     (line.split("==") for line in pins)}:
        raise RuntimeError("Installed packages differ from inference lock")
    # PyPI publishes advisories for the public version of the official CPU wheel.
    installed.remove(("torch", "2.14.1+cpu"))
    installed.add(("torch", "2.14.1"))
    scanned = {(norm(x["name"]), x["version"]) for x in audit}
    if len(installed)!=45 or installed != scanned or any(x.get("skip_reason") or x["vulns"] != [] for x in audit):
        raise RuntimeError("Require complete clean audit of installed versions")
    report["revision"] = "7ae557604adf67be50417f59c2c2f167def9a775"
    for name, expected in INPUT_SHA256.items():
        with Path(name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise RuntimeError("Research input mismatch")


def run():
    global deadline
    verify()
    threading.Thread(target=watch,daemon=True).start()
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    opts = dict(local_files_only=True, trust_remote_code=False)
    tok = AutoTokenizer.from_pretrained(str(V/"qwen"), **opts)
    base = AutoModelForCausalLM.from_pretrained(str(V/"qwen"), use_safetensors=True,
                                               dtype=torch.float32, **opts)
    model = PeftModel.from_pretrained(base, "lora_adapter", is_trainable=False,
                                     use_safetensors=True, **opts).eval()
    if any(p.device.type != "cpu" for p in model.parameters()):
        raise RuntimeError("CPU only")
    if sum("lora_" in n for n,_ in model.named_parameters()) != 336:
        raise RuntimeError("Adapter tensor count mismatch")
    data = Path("validation.jsonl").read_text(encoding="utf8").splitlines()
    if len(data)!=200:
        raise ValueError("Unexpected validation set")
    for i in random.Random(42).sample(range(200),10):
        messages = json.loads(data[i])["messages"]
        _, guard = guarded_answer(messages[1]["content"])
        if guard != "unverified_information":
            raise RuntimeError("Blocked by guardrails: "+guard)
        text = tok.apply_chat_template(messages[:2], tokenize=False, add_generation_prompt=True)
        ids = tok(text, add_special_tokens=False, return_tensors="pt").input_ids
        n = ids.shape[1]
        ref = tok(messages[2]["content"], add_special_tokens=False, return_tensors="pt").input_ids
        if not 0 < n < 512:
            raise ValueError("Prompt exceeds bound")
        ref = ref[:,:512-n]
        full = torch.cat([ids,ref],dim=1)
        labels = full.clone()
        labels[:,:n] = -100
        row = {}
        for mode in ("base","lora"):
            with torch.inference_mode(), (model.disable_adapter() if mode=="base" else contextlib.nullcontext()):
                loss = model(input_ids=full,labels=labels,use_cache=False).loss.item()
                t = time.monotonic()
                deadline = min(start+1800,t+120)
                out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                     max_new_tokens=64, do_sample=False, num_beams=1,
                                     pad_token_id=tok.eos_token_id)
                elapsed = time.monotonic()-t
                deadline = start+1800
                generated = out[0,n:].tolist()
                if not generated or elapsed>120 or not math.isfinite(loss):
                    raise RuntimeError("Invalid inference result")
                def words(tokens):
                    return collections.Counter(re.findall(r"\w+",tok.decode(tokens,skip_special_tokens=True).lower()))
                a,b = words(generated),words(ref[0].tolist())
                f1 = 2*sum((a & b).values())/(sum(a.values())+sum(b.values()))
                row[mode] = dict(seconds=elapsed, tokens=len(generated), tokens_per_second=len(generated)/elapsed,
                                 reference_loss=loss, word_f1=f1)
        report["rows"].append(row)
        if len(report["rows"]) == 1:
            print("Paired smoke passed", flush=True)
    rows = report.pop("rows")
    for mode in ("base", "lora"):
        report[mode] = {k: statistics.mean(r[mode][k] for r in rows) for k in row[mode]}
    report.update(status="complete", sample_count=len(rows),
                  lora_word_f1_wins=sum(r["lora"]["word_f1"] > r["base"]["word_f1"] for r in rows),
                  peak_rss_mib=peak, min_available_mib=minimum,
                  elapsed_seconds=round(time.monotonic()-start, 3))
    with dest.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(dest)


if __name__ == "__main__":
    run()
