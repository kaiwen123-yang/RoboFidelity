"""Separate short, equal-work probes from full PPO seeds and E12 panels."""
FRESH=('coupled','peak','swap','band')
BRIDGE=('holdonly','swaponly','holdband','swapband')
def register(line,add):
    if line=='forecast':
        for seed in (7661,7662,7663):
            for kind,arms,mem in [('wide',('actionmix','plainmix','rolemix'),33792),
                                  ('rank',('order','match','gain'),22528)]:
                for arm in (arms[:1] if seed==7661 else arms):
                    add(f'{kind}-{arm}-{seed}','predict',[kind,arm,seed],[1,7,mem,2],0,int(seed!=7661),2)
        return
    if line=='recover':
        for kind in ('ledger','plainmix','rolemix'):
            add(f'recover-{kind}','recover',[kind],[1,3,0,1] if kind=='ledger' else [1,8,12288,2],0,0,3)
        return
    if line=='contrast':
        for seed in (7661,7662,7663):
            for arm in ('ref','null','delta','joint'):
                add(f'contrast-{arm}-{seed}','contrast',[arm,seed],[1,7,34816,2],0,int(seed!=7661),1)
        return
    if line=='gpu':
        for p,width in enumerate((4,6,8)):
            for i in range(24):
                add(f'g{width}-{i:02d}','train',['probe','coupled',8111+i],[1,4,4400,1],0,p,width,
                    match=f'g4-{i:02d}' if p else None)
        return
    if line!='learn':raise ValueError(line)
    # Train four actors first, then the first three independent panels for every actor.
    # Later blocks may fill any available slot after that arm's own training finishes.
    for j,seed in enumerate([8011,7914,8012,7915,8013,7916,8014,8015,8016]):
        arms=BRIDGE if seed<8000 else FRESH
        for mode in ('train','now','lag30','straight'):
            for arm in arms:
                tag=f'fit-{arm}-{seed}'
                fit=mode=='train'
                add(tag if fit else f'e-{arm}-{seed}-{mode}','train',[mode,arm,seed],
                    [1,4,4400,1] if fit else [1,6,5600,2],0 if fit else 384,
                    0 if not j else 1,4 if not j else 6,needs=[] if fit else [tag])
