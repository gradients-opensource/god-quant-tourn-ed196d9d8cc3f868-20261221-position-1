import json
import os
import sys
import time

def main():
    spec = json.load(open(sys.argv[1]))
    t0 = time.time()
    from pathlib import Path
    from transformers import AutoTokenizer
    from quantkit_r3.data import supervised_examples
    tok = AutoTokenizer.from_pretrained(spec['model_dir'])
    cal = spec.get('calibration_path')
    ex = supervised_examples(Path(spec['dataset_path']), spec['dataset_type'], tok, max_tokens=spec.get('max_tokens'), max_len=2048, seed=int(spec['seed']), exclude=Path(cal) if cal else None, log=lambda *a: None)
    tmp = spec['rows'] + '.tmp'
    with open(tmp, 'w') as f:
        for ids, lab in ex:
            f.write(json.dumps({'input_ids': list(ids), 'labels': list(lab)}) + '\n')
    os.replace(tmp, spec['rows'])
    print(f"[gen_rows {time.strftime('%H:%M:%S')}] {len(ex)} rows tokenised in {time.time() - t0:.1f} s", flush=True)
if __name__ == '__main__':
    main()
