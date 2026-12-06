"""Qualify a new difficulty without discarding an economic or low-rank parent policy."""
import secrets
import numpy as np
from az_campaign import ROOT,az,read,write,seeds,sig
from achievement_decks import stage_path,inventory
from achievement_gate import certified
from ladder_finetune import deploy
from ladder_store import encode,sha,verdict


def transferred(back,stake):
    if stake<=1:return None
    prev=stage_path(back,stake-1)
    if not (prev/"native-win.json").is_file():return None
    wins,p,_=certified(back,stake-1)
    assert wins>=24 and read(prev/"native-win.json")["candidate_sha256"]==sha(encode(p))
    advanced = any(k in p for k in ("budget","specialist_source","round_policy","tag_weights","joint_source",
                                    "phase_choices","market_student","adaptive_market","successor_backbone","public_guard","blue_value","blue_hand_order","blue_relay","blue_opening","blue_draw","recovery_source","blue_trade","purple_planets","purple_first_tag","purple_farm","purple_search","purple_swap","purple_combine"))
    return p if advanced else None


def next_gate(back,stake,parent):
    from achievement_budget import match
    from achievement_specialist import train,play
    st=stage_path(back,stake);st.mkdir(exist_ok=True,parents=True)
    assert max(inventory().get(back,{}),default=0)+1==stake
    proof_file=stage_path(back,stake-1)/"native-win.json"
    p=dict(parent,back=back,stake=stake,parent=sha(encode(parent)),parent_native=sig(proof_file))
    d=st/"child-training";d.mkdir(exist_ok=True)
    if not (d/"init.json").exists():write(d/"init.json",p)
    else:assert read(d/"init.json")==p
    if "blue_relay" in p:
        from blue_relay import child,evaluate as relay_evaluate
        p=child(p,d)
        evaluate=lambda ss:relay_evaluate(p,ss)
    elif ("recovery_source" in p and "budget" not in p) or any(k in p for k in ("round_policy","tag_weights","joint_source","phase_choices","market_student","adaptive_market","successor_backbone","public_guard","blue_value","blue_hand_order","blue_opening","blue_draw","blue_trade","purple_planets","purple_first_tag","purple_farm","purple_search","purple_swap","purple_combine")):
        from achievement_decks import episodes
        if "purple_combine" in p:
            from purple_combine import evaluate
        elif "purple_swap" in p:
            from purple_swap_policy import evaluate
        elif "purple_search" in p:
            from purple_public_policy import evaluate
        elif "purple_farm" in p:
            from purple_farm import evaluate
        elif "purple_first_tag" in p:
            from purple_first_tag import games as evaluate
        elif "purple_planets" in p:
            from purple_planets import evaluate
        elif "blue_trade" in p:
            from blue_lineup_trade import evaluate
        elif "recovery_source" in p:
            from blue_recovery import evaluate
        elif "blue_draw" in p:
            from blue_draw_equity import evaluate
        elif "blue_opening" in p:
            from blue_opening import evaluate
        elif "blue_hand_order" in p:
            from blue_hand_order import exam as evaluate
        elif "blue_value" in p:
            from blue_build_value import evaluate
        elif "public_guard" in p:
            from ordinary_public_guard import evaluate
        elif "successor_backbone" in p:
            from successor_backbone import evaluate
        elif "adaptive_market" in p:
            from successor_market_fit import evaluate
        elif "vote_rules" in p:
            from achievement_vote import evaluate
        elif "market_student" in p:
            from market_assess import evaluate
        elif "phase_choices" in p:
            from achievement_phase_policy import evaluate
        elif "joint_source" in p:
            from achievement_shared import ordinary as evaluate
        elif "tag_weights" in p:
            from achievement_skip import evaluate
        else:
            from achievement_tactics import evaluate
        m,c=deploy(p)
        for i in range(4):
            cp=d/f"candidate{i+1:02}.json"
            if cp.is_file():p=read(cp);continue
            panel=[s for s in seeds(f"TRANSFER-ROUND-{back}-{stake}-01",48,i*48) for _ in range(2)]
            rows,grad=episodes(m,c,p,panel,True,33801+i)
            returns=np.array([r["win"]+.025*min(8,r["proof"]["before_ante"]) for r in rows])
            step=((returns[::2]-returns[1::2])[:,None]*(grad[::2]-grad[1::2])).mean(0)
            p=dict(p,w=(np.asarray(p["w"])+.25*step/max(1.,np.linalg.norm(step))).clip(-1.4,1.4).tolist())
            write(d/f"games{i+1:02}.json",rows);write(cp,p)
        tactical=evaluate
        evaluate=lambda ss:tactical(p,ss)
    elif "budget" in p:
        m,c=deploy(p);mu=np.array(p["budget"]);dim=len(mu)
        for i in range(6):
            cp=d/f"candidate{i+1:02}.json"
            if cp.is_file():p=read(cp);mu=np.array(p["budget"]);continue
            rnd=np.random.default_rng(24300+100*stake+i)
            directions=np.linalg.qr(rnd.normal(size=(dim,4)))[0].T*dim**.5
            pop=np.vstack([mu+.65*directions,mu-.65*directions,mu[None]]).clip(-4,4)
            cohort=seeds(f"TRANSFER-BUDGET-{back}-{stake}-01",24,24*i)
            ss=[];ids=[]
            for s in cohort:
                for j in rnd.permutation(len(pop)):ss.append(s);ids.append(j)
            rows=match(m,c,p,ss,pop,np.array(ids),True)
            vals={j:{} for j in range(len(pop))}
            for r in rows:vals[r["option"]][r["seed"]]=r["win"]+.035*min(8,r["proof"]["before_ante"])
            a=np.array([[vals[j][s] for s in cohort] for j in vals])
            grad=(a[:4]-a[4:8]).mean(1)@directions/(4*.65)
            mu=(mu+.65*grad/(np.linalg.norm(grad)+.12)).clip(-3.2,3.2)
            p=dict(p,budget=mu.tolist(),transfer_training=dict(n=(i+1)*len(rows),round=i+1))
            write(d/f"games{i+1:02}.json",rows);write(cp,p)
        evaluate=lambda ss:match(m,c,p,ss,[p["budget"]],np.zeros(len(ss),int),False)
    else:
        train(d,p,12)
        p=read(d/"candidate12.json");m,c=deploy(p)
        evaluate=lambda ss:play(m,c,p,ss)[0]
    if not (st/"protocol.json").exists():
        used=set()
        for area in (ROOT/"runs/achievement-decks",ROOT/".runtime/copy60/ladder",ROOT/".runtime/ladder_private"):
            for f in area.rglob("protocol.json"):used.update(read(f).get("seeds",[]))
        for f in d.glob("games*.json"):used.update(r["seed"] for r in read(f))
        panel=set()
        while len(panel)<40:
            s="".join(secrets.choice("23456789ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(8))
            if s not in used:panel.add(s)
        write(st/"candidate.json",p)
        write(st/"protocol.json",dict(back=back,stake=stake,seeds=sorted(panel),minimum=24,one_attempt=True,
                                    sha256=sha(encode(p)),before_wins=inventory()[back],parent_native=sig(proof_file)))
    prot=read(st/"protocol.json");assert prot["sha256"]==sha(encode(p)) and prot["parent_native"]==sig(proof_file)
    if not (st/"gate.json").exists():
        rows=evaluate(prot["seeds"])
        assert len(rows)==40 and {r["seed"] for r in rows}==set(prot["seeds"])
        for r in rows:
            g=az.Game(r["seed"],back,stake,False)
            for a in r["tape"]:g.step(a)
            assert g.is_terminal() and g.run_won==bool(verdict(r["proof"]))==bool(r["win"])
            assert g.chips==r["proof"]["score"] and g.ante==r["proof"]["after_ante"]
            r["replayed"]=True
        write(st/"gate.json",rows)
    wins=sum(r["win"] for r in read(st/"gate.json"))
    write(st/"summary.json",dict(back=back,stake=stake,n=40,wins=wins,replayed=40,
                                minimum=24,candidate_sha256=sha(encode(p))))
    print("Transferred stake gate",back,stake,wins,"/40",flush=True)
