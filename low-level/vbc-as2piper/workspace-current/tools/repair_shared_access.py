#!/usr/bin/env python3
"""Open research data to teammates, preserving credentials and the B1 baseline.
No file contents are read, no symlinks are followed, no ownership is changed.
Run --apply as an owner; rerun as root only if another owner's files need chmod.
"""
import os,stat,json,argparse,time
from pathlib import Path
BASE=Path('/data/team/users/suhwan')
PRIVATE_DIRS={'codex-home','.codex','.ssh','.gnupg','.aws','.azure','.config','.kube','.git'}
PRIVATE_FILES={'auth.json','.netrc','.git-credentials','.env','.npmrc','.pypirc','credentials','credentials.json','service-account.json','id_rsa','id_ed25519','id_ecdsa','token','token.json','api_key','api-key'}
OUT=BASE/'vbc-as2piper/reports/shared_access_20261118'
def protected(p):
    return p.name in PRIVATE_DIRS or p.name in PRIVATE_FILES or p.name.startswith('.env.') or p.suffix.lower() in {'.pem','.key','.p12','.pfx'}
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--apply',action='store_true');args=parser.parse_args()
    os.umask(0o002);OUT.mkdir(parents=True,exist_ok=True)
    report={'base':str(BASE),'uid':os.geteuid(),'apply':args.apply,'scanned':0,'needed':0,'changed':0,'already_open':0,'protected_count':0,'failed':[],'walk_errors':[],'skip_baseline':str(BASE/'vbc-legacy'),'policy':'directories: add group rwx, other rx, setgid; files: add group rw, other r; existing executable files: also group/other x; credentials, .git metadata, private Codex home excluded'}
    timestamp=time.strftime('%Y%m%dT%H%M%SZ',time.gmtime());record=OUT/('chmod_'+timestamp+'.jsonl')
    with record.open('w') as journal:
        def visit(p):
            if p.is_symlink() or protected(p):return
            try:
                s=p.stat();mode=stat.S_IMODE(s.st_mode)
                if stat.S_ISDIR(s.st_mode):desired=mode|0o2775
                elif stat.S_ISREG(s.st_mode):desired=mode|0o0664|(0o011 if mode&0o111 else 0)
                else:return
                report['scanned']+=1
                if mode==desired:report['already_open']+=1;return
                report['needed']+=1
                item={'path':str(p),'before':oct(mode),'after':oct(desired),'owner_uid':s.st_uid,'group_gid':s.st_gid}
                if args.apply:
                    try:os.chmod(str(p),desired);report['changed']+=1;item['status']='changed'
                    except OSError as e:item.update(status='failed',error=str(e));report['failed'].append(item)
                else:item['status']='planned'
                journal.write(json.dumps(item)+'\n')
                if report['needed']%10000==0:print('scanned=%d needed=%d changed=%d failed=%d'%(report['scanned'],report['needed'],report['changed'],len(report['failed'])),flush=True)
            except OSError as e:report['walk_errors'].append({'path':str(p),'error':str(e)})
        # Base is already publicly traversable; chmod it only when owner permissions allow it.
        s=BASE.stat()
        if stat.S_IMODE(s.st_mode)&0o005!=0o005:visit(BASE)
        for cur,dirs,files in os.walk(str(BASE),followlinks=False,onerror=lambda e:report['walk_errors'].append(str(e))):
            retained=[]
            for name in dirs:
                p=Path(cur,name)
                if p==BASE/'vbc-legacy' or protected(p) or p.is_symlink():report['protected_count']+=1;continue
                visit(p);retained.append(name)
            dirs[:]=retained
            for name in files:
                p=Path(cur,name)
                if protected(p) or p.is_symlink():report['protected_count']+=1;continue
                visit(p)
    report['journal']=str(record)
    (OUT/('result_'+timestamp+'.json')).write_text(json.dumps(report,indent=2))
    (OUT/'latest.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k not in ['failed','walk_errors']},indent=2),flush=True)
    print('failed=%d walk_errors=%d'%(len(report['failed']),len(report['walk_errors'])),flush=True)
if __name__=='__main__':main()
