p='/data/team/users/suhwan/vbc-as2piper/github-export-tools/backup-as2rebot/README_KO.md'; L=open(p).read().split('\n'); n=0
for i,l in enumerate(L):
    if 'final_seed1로 처음부터 최대 45,000회 돌린다(72~74절, 시작 전)' in l: L[i]=l=l.replace('(72~74절, 시작 전)','(지연 6,000회부터, 72~75절, 시작 전)'); n+=1
    if l.startswith('| `diag_HW2c_delay`') and '75절' not in l: j=l.index('`',4)+1; L[i]=l[:j]+' (**4,630회에 종료, 채택하지 않음, 75절**)'+l[j:]; n+=1
open(p,'w').write('\n'.join(L)); print('changed',n)
