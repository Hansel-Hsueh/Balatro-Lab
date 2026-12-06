"""Resume an intact native shop autosave after a provably unread mailbox request."""
import time
from az_campaign import read, write
from achievement_decks import inventory,stage_path
from copy_curriculum import source_unchanged
from copy_play import brief
import copy_session as session
from copy_stage_run import controller_lock,record
from ladder_store import _table,read as raw,sha


def public_shop(path,previous):
    saved=_table(raw(path))
    data=saved["GAME"]
    assert not data.get("seeded") and not data.get("challenge") and not data.get("won")
    assert previous["state"]=="SHOP" and saved["STATE"]==5
    scalar=dict(ante=data["round_resets"]["ante"],round=data["round"],money=data["dollars"],
                chips=data["chips"],hands=data["current_round"]["hands_left"],discards=data["current_round"]["discards_left"])
    assert all(previous[key]==x for key,x in scalar.items())
    visible={}
    for area,name in [("jokers","jokers"),("consumeables","consumables"),("shop_jokers","shop"),
                      ("shop_vouchers","vouchers"),("shop_booster","boosters")]:
        cards=saved["cardAreas"].get(area,{}).get("cards",{})
        visible[name]=[c["save_fields"]["center"] if c.get("facing")=="front" and
                       not c.get("ability",{}).get("wheel_flipped") else None
                       for _,c in sorted(cards.items())]
    return dict(back=saved["BACK"]["key"],stake=data["stake"],scalars=scalar,areas=visible,
                last_consumable=data.get("last_tarot_planet"))


def run():
    with controller_lock():
        assert source_unchanged()
        ident,mail=session.target()
        pid=read(session.pidfile());back,stake=pid["back"],pid["stake"]
        directory=stage_path(back,stake)/"native"
        intent=read(directory/"pending-action.json")
        last=intent["previous"];attempt=intent["attempt"]
        name=f"unread-{attempt}-{last['serial']}"
        receipt=directory/(name+".json");request=mail/"request";archived=mail/name
        save=mail/"1/save.jkr"
        if receipt.exists():
            checkpoint=read(receipt)
            assert checkpoint["intent"]==intent
        else:
            assert session.live() and (mail/"fatal").exists() and not (mail/"ready").exists()
            failure=raw(mail/"fatal").decode("utf8")
            assert "Could not open file request (not found)" in failure
            assert raw(request).decode("ascii")=="act "+intent["action"]
            assert save.stat().st_mtime_ns >= (directory/"pending-action.json").stat().st_mtime_ns
            before=public_shop(save,last)
            assert (before["back"],before["stake"])==(back,stake)
            checkpoint=dict(identity=ident["identity"],old_pid=pid["pid"],failure=failure,intent=intent,
                            save_sha256=sha(raw(save)),observed=before,
                            stake_wins=inventory()[back].get(stake,0),phase="unread")
            write(receipt,checkpoint)
        if session.live() and read(session.pidfile())["pid"]==checkpoint["old_pid"]:
            (mail/"stop").touch(exist_ok=True)
            for _ in range(180):
                if not session.live():break
                time.sleep(.10)
            assert not session.live(),"normal private game shutdown not yet complete"
        if not session.live():
            assert sha(raw(save))==checkpoint["save_sha256"] and source_unchanged()
            if request.exists():
                assert not archived.exists() and raw(request).decode("ascii")=="act "+intent["action"]
                request.rename(archived)
            assert raw(archived).decode("ascii")=="act "+intent["action"]
            checkpoint["phase"]="saved_shop_verified"
            write(receipt,checkpoint)
            session.launch(stake,back)
            assert session.call("achievements")["steam_ok"]
            v=session.call("start_stage",75)
        else:
            assert read(session.pidfile())["pid"]!=checkpoint["old_pid"]
            v=session.call("state")
        before=checkpoint["observed"]
        assert v["deck"]==back and v["stake"]==stake and v["state"]=="SHOP"
        assert all(v[k]==value for k,value in before["scalars"].items())
        for name,keys in before["areas"].items():
            got=[x.get("key") for x in v.get(name) or []]
            assert len(keys)==len(got) and all(k is None or k==g for k,g in zip(keys,got)),(name,keys,got)
        assert v.get("last_tarot_planet")==before["last_consumable"] and inventory()[back].get(stake,0)==checkpoint["stake_wins"]
        checkpoint.update(phase="resumed",new_pid=read(session.pidfile())["pid"],resumed=brief(v),
                          profile_verified=True,original_verified=source_unchanged())
        write(receipt,checkpoint)
        record(directory/"actions.jsonl",dict(attempt=attempt,recovered_unread_request=intent["action"],
                     never_dispatched=True,native_continue=True,proof=receipt.name,state=brief(v)))
        (directory/"pending-action.json").unlink()
        print("Same native shop resumed",back,stake,"attempt",attempt,brief(v),flush=True)


if __name__=="__main__":run()
