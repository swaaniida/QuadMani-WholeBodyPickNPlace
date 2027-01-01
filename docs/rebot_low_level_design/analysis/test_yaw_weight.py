"""Option yaw_weight: the default is VBC's .5 and the option changes only that one scale. Usage: python3 -m tests.test_yaw_weight"""
import isaacgym, json
from as2rebot.configs import canonical, class_to_dict, configs, difference, options


def main():
    plain = lambda opt: [json.loads(canonical(class_to_dict(c))) for c in configs(opt)]
    changed = lambda a, b: sum((difference(x, y) for x, y in zip(plain(a), plain(b))), [])
    base = options('V'); assert plain(base)[0]['rewards']['scales']['tracking_ang_vel'] == .5
    assert changed(base, {k: v for k, v in base.items() if k != 'yaw_weight'}) == []        # checkpoints from earlier runs
    assert changed(base, options('V', dict(yaw_weight=2.))) == [('/rewards/scales/tracking_ang_vel', .5, 2.)]
    try: configs(options('V', dict(yaw_weight=-1.)))
    except AssertionError: pass
    else: raise SystemExit('a negative weight would punish tracking')
    print('yaw weight: PASS')


if __name__ == '__main__': main()
