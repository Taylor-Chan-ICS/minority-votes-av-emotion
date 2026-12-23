"""Same nearest-frame temporal sampling without converting every decoded RGB frame."""
import av,numpy as np

def at_times(path,targets):
    targets=np.asarray(targets,dtype=float);order=np.argsort(targets,kind='stable');sorted_targets=targets[order];selected=[]
    assert len(targets)>0 and targets.min()>=0
    with av.open(str(path)) as container:
        stream=container.streams.video[0];previous=None;previous_time=None;first_time=None
        for i,frame in enumerate(container.decode(video=0)):
            timestamp=float(frame.time) if frame.time is not None else i/float(stream.average_rate or 30)
            if first_time is None:first_time=timestamp
            timestamp-=first_time
            while len(selected)<len(targets) and timestamp>=sorted_targets[len(selected)]:
                t=sorted_targets[len(selected)];chosen=previous if previous is not None and abs(previous_time-t)<=abs(timestamp-t) else frame
                selected.append(chosen)
            previous=frame;previous_time=timestamp
            if len(selected)==len(targets):break
        if previous is None:raise ValueError('No decoded video frames')
        selected.extend([previous]*(len(targets)-len(selected)))
    converted={};result=[None]*len(targets)
    for original,frame in zip(order,selected):
        key=id(frame)
        if key not in converted:converted[key]=frame.to_ndarray(format='rgb24')
        result[original]=converted[key]
    return result

def sample(path,count):
    selected=[]
    with av.open(str(path)) as container:
        stream=container.streams.video[0]
        duration=float(stream.duration*stream.time_base) if stream.duration else container.duration/av.time_base
        targets=(np.arange(count)+.5)*duration/count
        previous=None;previous_time=None;first_time=None
        for i,frame in enumerate(container.decode(video=0)):
            timestamp=float(frame.time) if frame.time is not None else i/float(stream.average_rate or 30)
            if first_time is None:first_time=timestamp
            timestamp-=first_time
            while len(selected)<count and timestamp>=targets[len(selected)]:
                t=targets[len(selected)]
                chosen=previous if previous is not None and abs(previous_time-t)<=abs(timestamp-t) else frame
                selected.append(chosen)
            previous=frame;previous_time=timestamp
            if len(selected)==count:break
        if previous is None:raise ValueError('No decoded video frames')
        selected.extend([previous]*(count-len(selected)))
    converted={}
    values=[]
    for frame in selected:
        key=id(frame)
        if key not in converted:converted[key]=frame.to_ndarray(format='rgb24')
        values.append(converted[key])
    return values
