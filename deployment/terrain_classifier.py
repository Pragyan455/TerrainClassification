# Pybricks template. Run train_knn.py to embed the trained model.
MODEL = None

def mean(xs): return sum(xs)/len(xs)
def std(xs):
    m=mean(xs)
    return (sum((x-m)**2 for x in xs)/len(xs))**0.5

def features(samples):
    return [mean([r[i] for r in samples]) for i in range(5)]+[std([r[i] for r in samples]) for i in range(5,10)]

def predict(values):
    z=[(values[j]-m)/s for j,m,s in zip(MODEL['indices'],MODEL['mean'],MODEL['scale'])]
    distances=[(sum((a-b)**2 for a,b in zip(z,p)),i) for i,p in enumerate(MODEL['points'])]
    distances.sort()
    votes=[0]*5
    for _,i in distances[:MODEL['k']]: votes[MODEL['labels'][i]]+=1
    return votes.index(max(votes))

def main():
    if MODEL is None: raise RuntimeError('Use generated terrain_classifier_ready.py')
    from pybricks.hubs import PrimeHub
    from pybricks.pupdevices import Motor
    from pybricks.parameters import Port,Direction,Button
    from pybricks.tools import wait,StopWatch
    hub=PrimeHub()
    left=Motor(Port.A,Direction.COUNTERCLOCKWISE)
    right=Motor(Port.B,Direction.CLOCKWISE)
    hub.system.set_stop_button(Button.RIGHT)
    try:
        print('CENTER to start; RIGHT to stop')
        while Button.CENTER not in hub.buttons.pressed(): wait(20)
        while Button.CENTER in hub.buttons.pressed(): wait(20)
        left.run(300); right.run(300); wait(500)
        timer=StopWatch(); target=0; samples=[]
        while True:
            remaining=target-timer.time()
            if remaining>0: wait(remaining)
            ax,ay,az=hub.imu.acceleration(); pitch,roll=hub.imu.tilt(); gx,gy,gz=hub.imu.angular_velocity()
            samples.append((pitch,left.load(),right.load(),left.speed(),right.speed(),ax,ay,az,gy,gz))
            target+=50
            if len(samples)==MODEL['window']:
                cid=predict(features(samples)); samples=[]
                print(MODEL['names'][cid]); hub.display.number(cid)
                # Stop on predicted blockage to protect the motors.
                if cid==4: break
            if timer.time()>target: target=timer.time()
    finally:
        left.brake(); right.brake(); hub.system.set_stop_button(Button.CENTER)

if __name__=='__main__': main()
