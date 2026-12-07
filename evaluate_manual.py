"""Evaluate frozen questions on an external PDF; do not redistribute its text."""
import argparse,hashlib,json,os,tempfile,time
from pathlib import Path
from document_assistant.store import Store
from document_assistant.core import retrieve,answer

def main():
    p=argparse.ArgumentParser();p.add_argument('pdf');p.add_argument('--cases',default='evaluation/real-manual-cases.json');p.add_argument('--output',default='reports/real-manual.json');a=p.parse_args()
    spec=json.loads(Path(a.cases).read_text());data=Path(a.pdf).read_bytes()
    if hashlib.sha256(data).hexdigest()!=spec['sha256']:raise ValueError('Source PDF changed; record a separate evaluation')
    rows=[]
    with tempfile.TemporaryDirectory() as d:
        store=Store(d);store.add(data,'Arduino UNO R3 datasheet');passages=store.passages()
        for case in spec['cases']:
            start=time.perf_counter();r=answer(case['question'],retrieve(passages,case['question']),os.getenv('COFFEE_CHAT_URL','http://127.0.0.1:18086'))
            good=r['status']=='insufficient_evidence' if case['category']=='unsupported' else r['status']=='answered' and all(t.casefold() in r['answer'].casefold() for t in case['expected_terms']) and any(s['page']==case['page'] for s in r['sources'])
            row={'id':case['id'],'category':case['category'],'passed':good,'status':r['status'],'pages':[s['page'] for s in r['sources']],'answer_sha256':hashlib.sha256(r['answer'].encode()).hexdigest(),'elapsed_ms':(time.perf_counter()-start)*1000};rows.append(row);print(row,flush=True)
    summary={c:{'passed':sum(r['passed'] for r in rows if r['category']==c),'total':sum(r['category']==c for r in rows)} for c in ['answerable','unsupported']}
    report={'source':spec['source'],'pdf_sha256':spec['sha256'],'case_file_sha256':hashlib.sha256(Path(a.cases).read_bytes()).hexdigest(),'summary':summary,'gate_passed':summary['answerable']['passed']>=spec.get('minimum_answerable',8) and summary['unsupported']['passed']==summary['unsupported']['total'],'limitations':'One English manual; assistant-authored factual questions and page/term checks, not independent human semantic grading. Source text not redistributed.','rows':rows}
    Path(a.output).write_text(json.dumps(report,indent=2));print(summary)
if __name__=='__main__':main()
