"""Create a portable practical-only archive; preserve original files and omit environments/docs.

    .venv/bin/python tools/package_practical.py                         # ~6.5 GB, everything the site and tests need
    .venv/bin/python tools/package_practical.py --with-armenian-models  # + the 3 XLM-R models of the Armenian mode (+3.2 GB)

Experiment checkpoints (Armenian, CoAID, DeBERTa, extra seeds) are left out: their validation/test predictions are in
reports/, so every analysis step of tools/reproduce.sh runs without them; `tools/reproduce.sh full` retrains them.
"""
from pathlib import Path
import tarfile,hashlib,json,sys
root=Path(__file__).resolve().parents[1]
output=root/'deliverables/Final_Practical_Code.tar.gz'
output.parent.mkdir(parents=True,exist_ok=True)
temporary=output.with_suffix('.gz.partial')
skip={'.git','.venv','.pytest_cache','.ruff_cache','__pycache__','.ipynb_checkpoints','deliverables','logs','reports_snapshot_before_reproduce',
      'qa-bug-hunt'}  # qa-bug-hunt: QA run artefacts (failing repro tests by design), not part of the project
# models not used by the working system: stopped RoBERTa-large run, superseded MarianMT and NLI weights
unused_models={'fakenewsnet_rl_title','mt_hy_en','mt_ru_en',  # models/nli stays: llm_baseline (reproduce.sh) uses it
               'armenian_smoke','coaid','v6','seeds','armenian','armenian_seeds','politifact2026_seeds','politifact2026_deberta','politifact2026_evidence'}  # experiment checkpoints, see docstring
ARMENIAN_MODE={('armenian','fakenewsnet_xlmr_mix'),('armenian_seeds','fakenewsnet_xlmr_mix_s7'),('armenian_seeds','fakenewsnet_xlmr_mix_s2026')}
# the only documents shipped: the submitted coursework (Word) and its PDF
thesis=[root/'deliverables/Հանձնում/Կուրսային աշխատանք 3 – Ղազարյան Մարիամ.docx',root/'deliverables/Կուրսային աշխատանք 3 (25 էջ).pdf']
with_armenian='--with-armenian-models' in sys.argv[1:]
files=[]
for path in root.rglob('*'):
    rel=path.relative_to(root)
    if not path.is_file() or any(p in skip or p.startswith('docx_') for p in rel.parts):continue
    if any(p.endswith('_smoke') for p in rel.parts):continue  # smoke-test leftovers
    if rel.parts[0]=='models' and len(rel.parts)>2 and rel.parts[1] in unused_models:
        if not (with_armenian and len(rel.parts)>3 and tuple(rel.parts[1:3]) in ARMENIAN_MODE):continue
    if path.name.startswith('.env') or path.name in {'.DS_Store','.telegram_bot.lock'}:continue  # never ship secrets (Telegram token)
    if path.suffix in {'.docx','.pdf','.pyc'} or path.name in {'PRACTICAL_REPORT_HY.md','build_report.py','jupyter_server.log'}:continue
    files.append(path)
files+=thesis
with tarfile.open(temporary,'w:gz',compresslevel=1) as archive:
    for path in sorted(files):archive.add(path,arcname='FakeNews_Practical/'+str(path.relative_to(root)),recursive=False)
with tarfile.open(temporary,'r:gz') as archive:
    names=archive.getnames()
    assert not any(Path(n).name.startswith('.env') for n in names)
    assert not any(n.startswith('FakeNews_Practical/logs/') or any(part.endswith('_smoke') for part in Path(n).parts[:-1]) for n in names)
    assert not any('/qa-bug-hunt/' in n or n.endswith('.telegram_bot.lock') for n in names)
    assert all('FakeNews_Practical/'+str(path.relative_to(root)) in names for path in thesis)
    for required in ['models/nli/config.json','fakenews/armenian.py','fakenews/coaid.py','fakenews/stage6.py','fakenews/uncertainty.py','fakenews/news_search.py',
                     'reports/reliability/uncertainty.json','reports/armenian/RESULTS_RU.md','reports/coaid/RESULTS_RU.md',
                     'data/processed/fakenewsnet_hy.csv','reports/coaid/split_manifest.csv','tools/reproduce.sh',
                     'fakenews/fresh.py','fakenews/leakage.py','fakenews/explain_check.py','data/raw/fresh/politifact_2025_2026.csv',
                     'reports/fresh/predictions.csv','reports/leakage/leakage.json','reports/explain_check/summary.json',
                     'Final_Practical.ipynb','fakenews/social.py','models/fakenewsnet_v4.joblib','models/mt_nllb/config.json','data/raw/liar/train.tsv','models/active_models.json','reports/optimization/fakenewsnet/selected.joblib','START_HERE_HY.md',
                     'fakenews/politifact2026.py','fakenews/voice.py','fakenews/live.py','reports/politifact2026/split_manifest.csv','reports/politifact2026/results.csv',
                     'reports/politifact2026/RESULTS_RU.md','fakenews/selective.py','fakenews/evidence2026.py','fakenews/evidence_evaluate.py','reports/politifact2026_evidence/RESULTS_RU.md','reports/politifact2026_uncertain/selective.csv','fakenews/politifact2026_seeds.py','reports/politifact2026_seeds/summary.json','models/politifact2026/politifact2026_rb_meta/model.safetensors','data/raw/politifact2026/politifact_2023_2026.csv']:
        assert 'FakeNews_Practical/'+required in names
temporary.replace(output)
manifest={'archive':output.name,'files':len(files),'bytes':output.stat().st_size,'sha256':hashlib.file_digest(output.open('rb'),'sha256').hexdigest(),'armenian_mode_models':with_armenian,'excluded':'Python environment, .env secrets, logs, unused or experiment model weights ('+', '.join(sorted(unused_models))+'), other Word documents and PDF files, document renders and caches'}
(root/'deliverables/Final_Practical_Code.manifest.json').write_text(json.dumps(manifest,indent=2))
print(json.dumps(manifest))
