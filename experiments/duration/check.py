from tempfile import TemporaryDirectory
from train import ARMS, train, torch, Path, config, np
from onpolicy.envs.mpe.MPE_env import MPEEnv
from onpolicy.envs.mpe.matching import potential

for arm in ARMS:
    env = MPEEnv(config(arm,101), arm != 'baseline')
    for obj, x in zip(env.world.entities, [0,2,4,0,.05,4]):
        obj.state.p_pos = np.array([x,0.])
    for _ in range(3):
        if arm != 'baseline':
            np.testing.assert_allclose(potential(env.world,arm), -1.95 if arm=='assignment' else -.05)
        env.world.landmarks.reverse()
        env.world.agents.reverse()
    if arm != 'baseline':
        ctrl = MPEEnv(config('baseline',101))
        for e in (ctrl,env):
            e.seed(101)
            e.reset()
        initial = potential(env.world,arm)
        total = 0
        for t in range(25):
            act = np.eye(5)[[t%5,1,2]]
            a,r,_,_ = ctrl.step(act.copy())
            b,s,d,_ = env.step(act.copy())
            np.testing.assert_allclose(a,b)
            assert all(d) == (t==24)
            total += .99**t * (np.array(s)-np.array(r))
        np.testing.assert_allclose(total,-initial)
    with TemporaryDirectory() as tmp:
        ref, split = Path(tmp)/'ref', Path(tmp)/'split'
        for path,stop in [(ref,2000),(split,1000),(split,2000)]:
            train(arm,101,path,(0,1000,2000),stop)
        a,b = [torch.load(p/'2000.pt',weights_only=True) for p in (ref,split)]
        assert all(torch.equal(a[k][v],b[k][v]) for k in a for v in a[k])
        assert (ref/'updates.json').read_bytes()==(split/'updates.json').read_bytes()
        print('PASS',arm)
