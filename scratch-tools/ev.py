import wandb,sys
A=wandb.Api(timeout=40); want=sys.argv[1:]; g=lambda v,p='%.3g':'-' if v is None else p%v
for r in A.runs('quadruped_capstone/as2rebot-low'):
    if not r.name.startswith('mideval') or not any(w in r.name for w in want): continue
    for x in r.scan_history():
        print(r.name[12:],x.get('iteration'))
        for c in ('stand','forward_0.4','forward_0.8','backward_0.4','turn_0.6'):
            for k in ('air','floor'):
                q=lambda m:x.get('%s/%s/%s'%(c,k,m)); print('  %-13s%-6s'%(c,k),'fall',g(q('fall_pct')),'vx',g(q('vx')),'yaw',g(q('yaw')),'EE',g(q('ee_mm')),'pitch',g(q('pitch_deg')),'h',g(q('height_m')),'contact',[g(q('contact_'+l),'%.0f') for l in ('FL','FR','RL','RR')])
