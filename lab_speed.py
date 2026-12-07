"""Small, session-scoped training heartbeat. Observational only; never model input."""
from collections import deque
import time


class BatchRate:
    """BC decisions per wall second, weighted over the last 20 completed batches."""
    def __init__(self):
        self.samples=deque(maxlen=20)

    def record(self,steps,seconds):
        if steps>0 and seconds>0:self.samples.append((steps,seconds))

    def steps_s(self):
        if not self.samples:return None
        return sum(n for n,_ in self.samples)/sum(s for _,s in self.samples)


class TrainingPulse:
    INTERVAL=.25
    def __init__(self,run,start_games,wins,emit,clock=time.perf_counter):
        self.run=run;self.start_games=self.games=start_games;self.wins=wins
        self.emit=emit;self.clock=clock;self.due=0.;self.samples=deque(maxlen=20)
        self.phase='starting';self.step=0;self.ante=None;self.valid_done=self.valid_total=0
        self.opening=None

    def speed(self):
        if not self.samples:return None
        seconds=sum(s for _,s in self.samples);steps=sum(n for n,_ in self.samples);n=len(self.samples)
        return dict(run=self.run,start_games=self.start_games,game=self.games,samples=n,
                    steps_s=steps/seconds,steps_game=steps/n,games_min=60*n/seconds)

    def publish(self,force=False):
        now=self.clock()
        if not force and now<self.due:return
        self.due=now+self.INTERVAL
        self.emit(dict(run=self.run,phase=self.phase,games=self.games,wins=self.wins,
                       step=self.step,ante=self.ante,valid_done=self.valid_done,valid_total=self.valid_total,speed=self.speed(),
                       **({'opening':self.opening} if self.phase=='pretrain' else {})))

    def begin(self,phase,valid_total=0):
        changed=phase!=self.phase
        self.phase=phase;self.step=0;self.ante=None
        if changed:self.valid_done=0
        self.valid_total=valid_total;self.publish(changed)

    def pretraining(self,progress,total):
        self.opening=dict(done=progress['samples'],total=total)
        self.begin('pretrain')
        self.publish(progress['status']!='running')

    def mastery(self,progress,epoch_size):
        self.opening=dict(mastery=True,done=progress['samples'],epoch_size=epoch_size,validated=progress['validated'],status=progress['status'])
        self.begin('pretrain');self.publish(progress['status']!='running')

    def observer(self,tape):
        def observe(v,method,args,n,reward):
            if tape is not None:tape(v,method,args,n,reward)
            self.step+=1;self.ante=v['ante_num'];self.publish()
        return observe

    def trained(self,steps,seconds,games,wins):
        if self.phase!='train' or steps<1 or not seconds>0:raise ValueError('无效训练测速样本')
        self.samples.append((steps,seconds));self.games=games;self.wins=wins;self.step=0;self.ante=None
        return self.speed()

    def validated(self):
        self.valid_done+=1;self.step=0;self.ante=None;self.publish(self.valid_done==self.valid_total)
