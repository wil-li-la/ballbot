import json,os,time,subprocess
P=os.path.expanduser("~/ballbot/ballbot/config/heave.json")
def setc(d):
    open(P+".tmp","w").write(json.dumps(d)); os.replace(P+".tmp",P)
base={"lash":"none","level":False,"drive":True,"drive_feedback":False,"unit":"cm"}
setc({**base,"wave":"hold","h_cm":8.26})
subprocess.run(["bash","scripts/demo.sh","heave"],cwd=os.path.expanduser("~/ballbot/ballbot"),check=True)
t0=time.time()
while time.time()-t0<40:
    time.sleep(1)
    if "Robot running" in open("/tmp/run.log").read(): break
time.sleep(6)
marks=[]
runs=[(6.9,9.0,p) for p in (0.42,0.36,0.30,0.24)]+[(7.4,8.6,p) for p in (0.36,0.30,0.24,0.20)]+[(7.8,8.6,p) for p in (0.24,0.20)]
for lo,hi,p in runs:
    setc({**base,"wave":"square","lo_cm":lo,"hi_cm":hi,"period_s":p})
    marks.append((time.perf_counter(),lo,hi,p)); print("run",lo,hi,p,flush=True)
    time.sleep(6)
setc({**base,"wave":"hold","h_cm":8.26})
marks.append((time.perf_counter(),0,0,0))
json.dump(marks,open("/tmp/sweep_marks.json","w"))
time.sleep(2); print("done")
