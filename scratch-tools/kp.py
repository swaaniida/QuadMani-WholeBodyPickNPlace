def edit(p,*pairs):
    s=open(p).read()
    for a,b in pairs:
        assert s.count(a)==1,(p,s.count(a),a); s=s.replace(a,b)
    open(p,'w').write(s)
edit('as2rebot/configs.py',
("stiffness drawn between 1/4 and 1 of 400 / 100 because the final gains need the real arm","120/5 and 30/2 as on the B601-DM (physicalai plugin), stiffness drawn between .35 and 2 of that, which spans the gains of other arms with these motors"),
("[400.] * 3 + [100.] * 3; env","[120.] * 3 + [30.] * 3; env"),("arm_motor_strength_range = [.25, 1.]","arm_motor_strength_range = [.35, 2.]"))
edit('tests/test_hardware.py',("    assert (kp[:, :3] >= 100).all() and (kp[:, :3] <= 400).all() and (kp[:, 3:] >= 25).all() and (kp[:, 3:] <= 100).all() and kp[:, 0].std() > 30\n","    assert (kp[:, :3] >= 42).all() and (kp[:, :3] <= 240).all() and (kp[:, 3:] >= 10.5).all() and (kp[:, 3:] <= 60).all() and kp[:, 0].std() > 20\n"))
