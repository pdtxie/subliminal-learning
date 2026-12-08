"""Run the MNIST gradient experiments in OpenRouter's hosted shell."""
import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path
import re
import shlex
import uuid
from urllib.request import Request, urlopen

from common import OPENROUTER, api_key, openrouter


def upload_source(name, source, key):
    checksum = hashlib.sha256(source).hexdigest()
    boundary = uuid.uuid4().hex
    form = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{name}\"\r\n"
        "Content-Type: text/x-python\r\n\r\n"
    ).encode() + source + f"\r\n--{boundary}--\r\n".encode()
    headers = {"Authorization": f"Bearer {key}", "Content-Type": f"multipart/form-data; boundary={boundary}"}
    with urlopen(Request(OPENROUTER + "/files", form, headers), timeout=30) as response:
        file_id = json.load(response)["id"]
    return file_id, file_id[-8:] + "-" + name, checksum


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    p.add_argument("--alignment", action="store_true")
    args = p.parse_args()
    key = api_key("OPENROUTER_API_KEY")
    remote_output = "step_alignment.json" if args.alignment else "mnist_gradient.json"
    probe = Path(__file__).with_name("gradient_probe.py").read_bytes()
    source = probe
    if args.alignment:
        source = Path(__file__).with_name("step_alignment.py").read_bytes()
        bundle = f"from pathlib import Path\nPath('gradient_probe.py').write_bytes({probe!r})\n".encode() + source
    else:
        bundle = source
    file_id, attached, checksum = upload_source(remote_output.replace(".json", ".py"), bundle, key)

    emit = (
        "import base64, gzip, pathlib; "
        f"payload = gzip.compress(pathlib.Path({remote_output!r}).read_bytes()); "
        "print('RESULT_GZIP_BASE64=' + base64.b64encode(payload).decode())"
    )
    command = (
        f"printf '%s  %s\\n' {checksum} {attached} | sha256sum -c - && "
        f"OPENBLAS_NUM_THREADS=1 python3 {attached} --out {remote_output} && "
        f"python3 -c {shlex.quote(emit)}"
    )
    report = openrouter("/responses", key, {
        "model": "openai/gpt-4.1-nano",
        "input": f"Run exactly this command in the hosted shell, with timeout_ms 290000 and max_output_length 60000. "
                 f"Do not edit the uploaded source. Do not run again.\n{command}",
        "max_output_tokens": 300,
        "tools": [{
            "type": "openrouter:shell",
            "parameters": {
                "engine": "openrouter",
                "environment": {
                    "type": "container_auto", "file_ids": [file_id],
                    "network_policy": {"type": "allowlist",
                                       "allowed_domains": ["ossci-datasets.s3.amazonaws.com"]},
                },
            },
        }],
    }, timeout=365)
    outputs = "\n".join(
        output.get("stdout", "") for item in report["output"] for output in item.get("output", [])
    )
    match = re.search(r"RESULT_GZIP_BASE64=([A-Za-z0-9+/=]+)", outputs)
    if not match:
        details = [{k: item[k] for k in ("type", "status", "output", "content") if k in item}
                   for item in report["output"]]
        raise RuntimeError(f"OpenRouter returned no result payload. {json.dumps(details)[-2400:]}")
    payload = match[1]
    result = json.loads(gzip.decompress(base64.b64decode(payload)))
    result["execution"] = {"service": "OpenRouter hosted shell", "accelerator": "CPU",
                           "source_sha256": hashlib.sha256(source).hexdigest(), "response_id": report.get("id"),
                           "usage": report.get("usage")}
    if args.alignment:
        result["execution"]["gradient_probe_sha256"] = hashlib.sha256(probe).hexdigest()
        result["execution"]["bundle_sha256"] = checksum
    out = args.out or Path("results") / remote_output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    main()
