import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path
import json
import cv2
import numpy as np
from PIL import Image, ImageTk

def analyze(path):
    raw=np.fromfile(str(path),dtype=np.uint8)
    img=cv2.imdecode(raw,cv2.IMREAD_COLOR)
    if img is None: raise ValueError("Cannot read image")
    h,w=img.shape[:2]
    scale=min(1.,800/max(h,w))
    if scale<1: img=cv2.resize(img,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)
    gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    gray=cv2.GaussianBlur(gray,(3,3),0.7)
    gx=cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=3)
    gy=cv2.Sobel(gray,cv2.CV_32F,0,1,ksize=3)
    mag=cv2.magnitude(gx,gy)
    mag=np.clip(mag/max(float(np.percentile(mag,99)),1.),0,1)
    def period(axis):
        n=mag.shape[axis]
        maximum=min(int(n*.68),n-10)
        if maximum<=10:return None
        sig=mag.mean(axis=1-axis)
        sig=(sig-sig.mean()).astype(np.float32)
        f=np.fft.rfft(sig,n=2*n)
        ac=np.fft.irfft(f*np.conj(f))[:n]
        ac/=max(float(ac[0]),1e-8)
        candidates=[]
        for shift in range(10,maximum+1):
            if shift>10 and ac[shift]<ac[shift-1]:continue
            if shift<maximum and ac[shift]<ac[shift+1]:continue
            if ac[shift]>.08:candidates.append((float(ac[shift]),shift))
        candidates=sorted(candidates,reverse=True)[:28]
        if not candidates:candidates=[(0.,i) for i in range(10,maximum+1,max(1,(maximum-10)//35))]
        scores=[]
        for _,s in candidates:
            a,b=(mag[:,:-s],mag[:,s:]) if axis==1 else (mag[:-s,:],mag[s:,:])
            difference=float(np.mean(np.abs(a-b)))
            strength=float(np.mean((a+b)*.5))
            scores.append((max(0.,1.-difference/max(strength*1.35,.045)),s))
        scores.sort(reverse=True)
        if not scores or scores[0][0]<.54:return None
        best=scores[0][0]
        return min(s for q,s in scores if q>=max(.54,best-.045))
    dx,dy=period(1),period(0)
    pixels=(mag*255).astype(np.uint8)
    threshold=max(22,int(np.percentile(pixels,77)))
    wire=cv2.cvtColor(np.where(pixels>=threshold,0,255).astype(np.uint8),cv2.COLOR_GRAY2BGR)
    overlay=wire.copy()
    if dx:
        for x in range(dx,overlay.shape[1],dx):cv2.line(overlay,(x,0),(x,overlay.shape[0]-1),(0,180,0),1)
    if dy:
        for y in range(dy,overlay.shape[0],dy):cv2.line(overlay,(0,y),(overlay.shape[1]-1,y),(0,180,0),1)
    report={"source":Path(path).name,"working_size":list(reversed(mag.shape)),"horizontal_period":dx,"vertical_period":dy,"status":"AXIS-ALIGNED CANDIDATE" if dx and dy else "INCOMPLETE / UNPROVEN","warning":"Candidate only. No validated seamless tile or parametric vector reconstruction."}
    return img,wire,overlay,report

def save_png(path,image):
    ok,encoded=cv2.imencode(".png",image)
    if not ok:raise ValueError("PNG encoding failed")
    encoded.tofile(str(path))

class App:
    def __init__(self,root):
        self.root=root
        root.title("Geometric Structure Proof 0.1.1 — Offline")
        root.geometry("1160x740")
        self.result=None
        bar=ttk.Frame(root,padding=8);bar.pack(fill="x")
        ttk.Button(bar,text="Open Image + Analyze",command=self.open).pack(side="left",padx=4)
        ttk.Button(bar,text="Export Results",command=self.export).pack(side="left",padx=4)
        self.status=tk.StringVar(value="Open a pattern image to inspect its geometric repetition.")
        ttk.Label(bar,textvariable=self.status).pack(side="left",padx=12)
        panel=ttk.Frame(root,padding=8);panel.pack(fill="both",expand=True)
        self.labels=[]
        for i,name in enumerate(("Source","Detected edges","Edges + candidate grid")):
            frame=ttk.LabelFrame(panel,text=name,padding=5)
            frame.grid(row=0,column=i,sticky="nsew",padx=4)
            panel.columnconfigure(i,weight=1)
            label=ttk.Label(frame,anchor="center");label.pack(fill="both",expand=True)
            self.labels.append(label)
        panel.rowconfigure(0,weight=1)
        self.report=tk.Text(root,height=10,wrap="word")
        self.report.pack(fill="x",padx=12,pady=8)
        self.report.insert("1.0","No analysis yet.")
    def show(self,label,img):
        rgb=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
        h,w=rgb.shape[:2]
        factor=min(360/w,450/h,1.)
        if factor<1:rgb=cv2.resize(rgb,(max(1,round(w*factor)),max(1,round(h*factor))))
        photo=ImageTk.PhotoImage(Image.fromarray(rgb))
        label.configure(image=photo);label.image=photo
    def open(self):
        path=filedialog.askopenfilename(filetypes=[("Images","*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp")])
        if not path:return
        try:
            self.result=analyze(path)
            for label,img in zip(self.labels,self.result[:3]):self.show(label,img)
            report=self.result[3]
            self.report.delete("1.0","end")
            self.report.insert("1.0",json.dumps(report,indent=2))
            self.status.set(report["status"])
        except Exception as e:messagebox.showerror("Analysis error",str(e))
    def export(self):
        if self.result is None:return messagebox.showinfo("Nothing to export","Analyze an image first.")
        folder=filedialog.askdirectory(title="Choose export folder")
        if not folder:return
        try:
            for name,img in zip(("source_working.png","detected_edges.png","candidate_grid.png"),self.result[:3]):
                save_png(Path(folder)/name,img)
            (Path(folder)/"analysis.json").write_text(json.dumps(self.result[3],indent=2),encoding="utf-8")
            messagebox.showinfo("Export complete",f"Results saved in {folder}")
        except Exception as e:messagebox.showerror("Export error",str(e))

if __name__=="__main__":
    root=tk.Tk();App(root);root.mainloop()
