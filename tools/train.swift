import Foundation
import ImageIO
import CoreGraphics
import MetalPerformanceShadersGraph
setbuf(stdout,nil)
// Trains the head detector on the Mac GPU (MPSGraph, no downloads). Run from the project root:
//   swiftc -O -Ounchecked tools/train.swift -o /tmp/train
//   /tmp/train <out folder> <steps> <holdout 0-3, or -1 for none> <photo to exclude, or none> [folder of weights to start from]
// Then: node tools/export-model.js <out folder> 0.4 0.45
let A=CommandLine.arguments; let out=A[1], steps=Int(A[2])!, hold=Int(A[3])!, excl=A[4]
struct Img{var w:Int,h:Int,px:[Float],valid:[UInt8],pts:[(Float,Float,Float)],wt:Double}
func photo(_ n:String)->String{let k=["theatre":"8.39.24","festival":"8.40.11","stadium":"8.40.34"][n]!;let d="Crowd examples";return d+"/"+(try! FileManager.default.contentsOfDirectory(atPath:d).first{$0.contains(k)}!)}
func load(_ n:String)->Img{
 let im=CGImageSourceCreateImageAtIndex(CGImageSourceCreateWithURL(URL(fileURLWithPath:photo(n)) as CFURL,nil)!,0,nil)!
 let w=im.width,h=im.height;var b=[UInt8](repeating:0,count:w*h*4)
 let c=CGContext(data:&b,width:w,height:h,bitsPerComponent:8,bytesPerRow:w*4,space:CGColorSpace(name:CGColorSpace.sRGB)!,bitmapInfo:CGImageAlphaInfo.premultipliedLast.rawValue)!
 c.draw(im,in:CGRect(x:0,y:0,width:w,height:h))
 var p=[Float](repeating:0,count:w*h*3);for i in 0..<w*h{for k in 0..<3{p[i*3+k]=Float(b[i*4+k])/255}}
 var v=[UInt8](repeating:0,count:w*h);var pts:[(Float,Float,Float)]=[]
 for l in try! String(contentsOfFile:"tools/labels/\(n).txt",encoding:.utf8).split(separator:"\n"){let f=l.split(separator:" ");let g=f.dropFirst().map{Float($0)!}
  if f[0]=="R"{for y in Int(g[1])..<min(h,Int(g[1]+g[3])){for x in Int(g[0])..<min(w,Int(g[0]+g[2])){v[y*w+x]=1}}}else{pts.append((g[0],g[1],g[2]))}}
 if hold>=0{let q=n=="festival" ? 208:300;for y in 0..<h{for x in 0..<w{if (x/q+2*(y/q))%4==hold{v[y*w+x]=0}}}}
 return Img(w:w,h:h,px:p,valid:v,pts:pts,wt:n=="festival" ? 1.4:1)}
let imgs=["theatre","stadium","festival"].filter{$0 != excl}.map(load)
let S=256,B=12,O=S/2
struct Batch{var x:[Float],hm:[Float],sz:[Float],mk:[Float],pm:[Float]}
struct XR:RandomNumberGenerator{var s:UInt64;mutating func next()->UInt64{s ^= s<<13;s ^= s>>7;s ^= s<<17;return s}}
var ir=XR(s:88172645463325252 &+ UInt64(getpid()))
func rnd(_ a:Float,_ b:Float)->Float{a+(b-a)*Float(ir.next()>>40)/16777216}
func make(_ R0:inout XR)->Batch{
 func rnd(_ a:Float,_ b:Float)->Float{a+(b-a)*Float(R0.next()>>40)/16777216}
 var bt=Batch(x:[Float](repeating:0,count:B*S*S*3),hm:[Float](repeating:0,count:B*O*O),sz:[Float](repeating:0,count:B*O*O),mk:[Float](repeating:0,count:B*O*O),pm:[Float](repeating:0,count:B*O*O))
 for b in 0..<B{
  let I=imgs[b%imgs.count]
  // anchor on a random valid labelled head (85%) or anywhere
  var ax:Float,ay:Float,asz:Float=25;var tries=0
  repeat{ if rnd(0,1)<0.85{let p=I.pts[Int(R0.next()>>33)%I.pts.count];ax=p.0;ay=p.1;asz=p.2}else{ax=rnd(0,Float(I.w));ay=rnd(0,Float(I.h));asz=I.w==2512 ? 38:I.w==1800 ? 19:15};tries+=1
  }while I.valid[min(I.h-1,Int(ay))*I.w+min(I.w-1,Int(ax))]==0 && tries<50
  // scale: target head size log-uniform; allow native far
  let tgt=exp(rnd(log(8),log(46)));var sc=tgt/asz;sc=min(max(sc,0.45),2.2);if rnd(0,1)<0.3{sc=rnd(0.85,1.2)}
  let th=rnd(-0.2,0.2),fl:Float=rnd(0,1)<0.5 ? -1:1,ox=rnd(0.15,0.85)*Float(S),oy=rnd(0.15,0.85)*Float(S)
  let c=cos(th),s=sin(th)
  // src = anchor + R*(dst-o)/sc
  let gain=exp(rnd(-0.35,0.35)),gam=exp(rnd(-0.3,0.3)),con=rnd(0.75,1.3),sat=rnd(0.3,1.4)
  let cg=(exp(rnd(-0.15,0.15)),exp(rnd(-0.15,0.15)),exp(rnd(-0.15,0.15))),noi=rnd(0,1)<0.5 ? rnd(0,0.04):0
  let bl=rnd(0,1)<0.3 ? rnd(0.3,1.0):0
  let cut=rnd(0,1)<0.0
  _=cut
  let ss=max(1,Int((1/sc).rounded(.up)))
  for y in 0..<S{for x in 0..<S{
   var r:Float=0,g:Float=0,bb:Float=0,n:Float=0
   for j in 0..<ss{for i in 0..<ss{
    let dx=(Float(x)+(Float(i)+0.5)/Float(ss)-ox)*fl/sc,dy=(Float(y)+(Float(j)+0.5)/Float(ss)-oy)/sc
    let u=ax+c*dx-s*dy-0.5,v=ay+s*dx+c*dy-0.5
    let u0=Int(u.rounded(.down)),v0=Int(v.rounded(.down));let fu=u-Float(u0),fv=v-Float(v0)
    if u0<0||v0<0||u0+1>=I.w||v0+1>=I.h{n+=1;continue}
    let k=(v0*I.w+u0)*3,k2=k+I.w*3
    let w0=(1-fu)*(1-fv),w1=fu*(1-fv),w2=(1-fu)*fv,w3=fu*fv
    I.px.withUnsafeBufferPointer{P in r+=P[k]*w0+P[k+3]*w1+P[k2]*w2+P[k2+3]*w3;g+=P[k+1]*w0+P[k+4]*w1+P[k2+1]*w2+P[k2+4]*w3;bb+=P[k+2]*w0+P[k+5]*w1+P[k2+2]*w2+P[k2+5]*w3}
    n+=1}}
   r/=n;g/=n;bb/=n
   let l=0.3*r+0.59*g+0.11*bb
   func f(_ q:Float,_ m:Float)->Float{var z=l+(q-l)*sat;z=max(0,z*m*gain);z=pow(z,gam);z=(z-0.4)*con+0.4;return min(max(z,0),1)}
   let q=((b*S+y)*S+x)*3;bt.x[q]=f(r,cg.0);bt.x[q+1]=f(g,cg.1);bt.x[q+2]=f(bb,cg.2)}}
  if bl>0{let base=b*S*S*3;var t=Array(bt.x[base..<base+S*S*3]);for y in 1..<S-1{for x in 1..<S-1{for k in 0..<3{let q=(y*S+x)*3+k;let a=(bt.x[base+q-3]+bt.x[base+q+3]+bt.x[base+q-S*3]+bt.x[base+q+S*3])*0.25;t[q]=bt.x[base+q]*(1-bl*0.7)+a*bl*0.7}}};bt.x.replaceSubrange(base..<base+S*S*3,with:t)}
  for q in (b*S*S*3)..<((b+1)*S*S*3){if noi>0{bt.x[q]+=rnd(-noi,noi)};bt.x[q]=(bt.x[q]-0.4)*3}
  // mask
  for y in 0..<O{for x in 0..<O{let dx=((Float(x)+0.5)*2-ox)*fl/sc,dy=((Float(y)+0.5)*2-oy)/sc;let u=Int(ax+c*dx-s*dy),v=Int(ay+s*dx+c*dy)
   let i=(b*O+y)*O+x; if u<0||v<0||u>=I.w||v>=I.h{bt.mk[i]=1}else{bt.mk[i]=Float(I.valid[v*I.w+u])}}}
  for p in I.pts{let ex=p.0-ax,ey=p.1-ay;let dx=(c*ex+s*ey)*sc*fl,dy=(-s*ex+c*ey)*sc
   let X=(dx+ox)/2-0.5,Y=(dy+oy)/2-0.5;let z=p.2*sc
   if X < -20||Y < -20||X>Float(O)+20||Y>Float(O)+20{continue}
   let sg=max(0.8,z*0.085+0.1);let R=Int(sg*3)+1;let cx=Int(X.rounded()),cy=Int(Y.rounded())
   for yy in max(0,cy-R)..<max(max(0,cy-R),min(O,cy+R+1)){for xx in max(0,cx-R)..<max(max(0,cx-R),min(O,cx+R+1)){
    let d2=Float((xx-cx)*(xx-cx)+(yy-cy)*(yy-cy));let g=exp(-d2/(2*sg*sg));let i=(b*O+yy)*O+xx
    if g>bt.hm[i]{bt.hm[i]=g}
    if d2<=max(1,sg*sg){bt.sz[i]=log(z/16);bt.pm[i]=1}}}}
 }
 return bt}
if out=="dump"{var r=XR(s:12345);let b=make(&r);var o=Data("P6\n\(S*4) \(S*3)\n255\n".utf8);for y in 0..<S*3{for x in 0..<S*4{let k=(y/S)*4+x/S,yy=y%S,xx=x%S;let h=b.hm[(k*O+yy/2)*O+xx/2],m=b.mk[(k*O+yy/2)*O+xx/2];for c in 0..<3{var v=b.x[((k*S+yy)*S+xx)*3+c]/3+0.4;if c==1{v=max(v,h)};if m==0{v*=0.4};o.append(UInt8(max(0,min(1,v))*255))}}};try! o.write(to:URL(fileURLWithPath:"dump.ppm"));exit(0)}
// graph
let dev=MTLCreateSystemDefaultDevice()!,G=MPSGraph(),mdev=MPSGraphDevice(mtlDevice:dev),q=dev.makeCommandQueue()!
typealias T=MPSGraphTensor
struct L{let n:String,k:Int,i:Int,o:Int,s:Int,d:Int}
let layers=[L(n:"a1",k:3,i:3,o:24,s:2,d:1),L(n:"a2",k:3,i:24,o:24,s:1,d:1),L(n:"b1",k:3,i:24,o:48,s:2,d:1),L(n:"b2",k:3,i:48,o:48,s:1,d:1),L(n:"c1",k:3,i:48,o:96,s:2,d:1),L(n:"c2",k:3,i:96,o:96,s:1,d:1),L(n:"d1",k:3,i:96,o:128,s:2,d:1),L(n:"d2",k:3,i:128,o:128,s:1,d:1),L(n:"d3",k:3,i:128,o:128,s:1,d:2),L(n:"uc",k:1,i:128,o:96,s:1,d:1),L(n:"c3",k:3,i:96,o:96,s:1,d:1),L(n:"ub",k:1,i:96,o:48,s:1,d:1),L(n:"b3",k:3,i:48,o:48,s:1,d:1),L(n:"ua",k:1,i:48,o:24,s:1,d:1),L(n:"a3",k:3,i:24,o:24,s:1,d:1),L(n:"hd",k:1,i:24,o:2,s:1,d:1)]
var W:[String:T]=[:],Bi:[String:T]=[:],vars:[(String,T,Int)]=[]
func ini(_ s:[Int],_ std:Float)->Data{var d=[Float](repeating:0,count:s.reduce(1,*));for i in d.indices{d[i]=sqrt(-2*log(rnd(1e-7,1)))*cos(rnd(0,6.283185))*std};return d.withUnsafeBytes{Data($0)}}
let initDir=A.count>5 ? A[5]:nil
func getI(_ n:String,_ s:[Int],_ std:Float)->Data{if let d=initDir{return try! Data(contentsOf:URL(fileURLWithPath:"\(d)/\(n).bin"))};return ini(s,std)}
for l in layers{let sh=[l.k,l.k,l.i,l.o]
 let std=l.n=="hd" ? Float(0.01):sqrt(2/Float(l.k*l.k*l.i))
 let w=G.variable(with:getI(l.n+"_w",sh,std),shape:sh.map{NSNumber(value:$0)},dataType:.float32,name:nil)
 var bd=[Float](repeating:0,count:l.o);if l.n=="hd"{bd[0] = -3.5}
 let bdat=initDir==nil ? bd.withUnsafeBytes{Data($0)}:getI(l.n+"_b",[l.o],0)
 let b=G.variable(with:bdat,shape:[NSNumber(value:l.o)],dataType:.float32,name:nil)
 W[l.n]=w;Bi[l.n]=b;vars.append((l.n+"_w",w,sh.reduce(1,*)));vars.append((l.n+"_b",b,l.o))}
func ph(_ s:[Int])->T{G.placeholder(shape:s.map{NSNumber(value:$0)},dataType:.float32,name:nil)}
let X=ph([B,S,S,3]),H=ph([B,O,O,1]),Z=ph([B,O,O,1]),M=ph([B,O,O,1]),P=ph([B,O,O,1]),lr=ph([1]),t1=ph([1]),t2=ph([1])
let k01=G.constant(0.1,dataType:.float32)
func conv(_ x:T,_ n:String,act:Bool=true)->T{let l=layers.first{$0.n==n}!
 let pad=(l.k/2)*l.d
 let ds=MPSGraphConvolution2DOpDescriptor(strideInX:l.s,strideInY:l.s,dilationRateInX:l.d,dilationRateInY:l.d,groups:1,paddingLeft:pad,paddingRight:pad,paddingTop:pad,paddingBottom:pad,paddingStyle:.explicit,dataLayout:.NHWC,weightsLayout:.HWIO)!
 let y=G.addition(G.convolution2D(x,weights:W[n]!,descriptor:ds,name:nil),Bi[n]!,name:nil)
 return act ? G.leakyReLU(with:y,alpha:0.1,name:nil):y}
func up(_ x:T,_ s:Int)->T{let c=x.shape![3].intValue,h=s/2;func n(_ a:[Int])->[NSNumber]{a.map{NSNumber(value:$0)}}
 let r=G.reshape(x,shape:n([B,h,1,h,1,c]),name:nil)
 let t=G.concatTensor(G.concatTensor(r,with:r,dimension:2,name:nil),with:G.concatTensor(r,with:r,dimension:2,name:nil),dimension:4,name:nil)
 return G.reshape(t,shape:n([B,s,s,c]),name:nil)}
let a=conv(conv(X,"a1"),"a2"),bb=conv(conv(a,"b1"),"b2"),cc=conv(conv(bb,"c1"),"c2")
let d1=conv(cc,"d1");let d2=G.addition(d1,conv(d1,"d2"),name:nil);let d3=G.addition(d2,conv(d2,"d3"),name:nil)
let c3=conv(G.addition(up(conv(d3,"uc"),S/8),cc,name:nil),"c3")
let b3=conv(G.addition(up(conv(c3,"ub"),S/4),bb,name:nil),"b3")
let a3=conv(G.addition(up(conv(b3,"ua"),S/2),a,name:nil),"a3")
let hd=conv(a3,"hd",act:false)
let lg=G.sliceTensor(hd,dimension:3,start:0,length:1,name:nil),zz=G.sliceTensor(hd,dimension:3,start:1,length:1,name:nil)
func K(_ v:Double)->T{G.constant(v,dataType:.float32)}
let one=K(1)
let p=G.clamp(G.sigmoid(with:lg,name:nil),min:K(1e-5),max:K(1-1e-5),name:nil)
let pos=G.cast(G.greaterThan(H,K(0.999),name:nil),to:.float32,name:"c")
let ip=G.subtraction(one,p,name:nil)
let lpos=G.multiplication(G.multiplication(pos,G.square(with:ip,name:nil),name:nil),G.logarithm(with:p,name:nil),name:nil)
let ih=G.subtraction(one,H,name:nil),ih4=G.square(with:G.square(with:ih,name:nil),name:nil)
let lneg=G.multiplication(G.multiplication(ih4,G.square(with:p,name:nil),name:nil),G.logarithm(with:ip,name:nil),name:nil)
let npos=G.addition(G.reductionSum(with:G.multiplication(pos,M,name:nil),axes:[0,1,2,3],name:nil),one,name:nil)
_=lpos;_=lneg;_=npos
let bce=G.addition(G.subtraction(G.reLU(with:lg,name:nil),G.multiplication(lg,H,name:nil),name:nil),G.logarithm(with:G.addition(one,G.exponent(with:G.negative(with:G.absolute(with:lg,name:nil),name:nil),name:nil),name:nil),name:nil),name:nil)
let ent=G.negative(with:G.addition(G.multiplication(H,G.logarithm(with:G.maximum(H,K(1e-6),name:nil),name:nil),name:nil),G.multiplication(ih,G.logarithm(with:G.maximum(ih,K(1e-6),name:nil),name:nil),name:nil),name:nil),name:nil)
let wb=G.multiplication(G.multiplication(M,G.addition(one,G.multiplication(H,K(4),name:nil),name:nil),name:nil),G.subtraction(bce,ent,name:nil),name:nil)
let lh=G.division(G.reductionSum(with:wb,axes:[0,1,2,3],name:nil),G.addition(G.reductionSum(with:G.multiplication(H,M,name:nil),axes:[0,1,2,3],name:nil),one,name:nil),name:nil)
let pmm=G.multiplication(P,M,name:nil)
let ls=G.division(G.reductionSum(with:G.multiplication(pmm,G.absolute(with:G.subtraction(zz,Z,name:nil),name:nil),name:nil),axes:[0,1,2,3],name:nil),G.addition(G.reductionSum(with:pmm,axes:[0,1,2,3],name:nil),one,name:nil),name:nil)
let loss=G.addition(lh,G.multiplication(ls,K(0.3),name:nil),name:nil)
let gr=G.gradients(of:loss,with:vars.map{$0.1},name:nil)
var gn:T=K(0);for v in vars{gn=G.addition(gn,G.reductionSum(with:G.square(with:gr[v.1]!,name:nil),axes:nil,name:nil),name:nil)}
let clip=G.minimum(one,G.division(K(5),G.addition(G.squareRoot(with:gn,name:nil),K(1e-6),name:nil),name:nil),name:nil)
var ops:[MPSGraphOperation]=[],emas:[(String,T,Int)]=[]
let emaD=ph([1])
for v in vars{let sh=v.1.shape!;let zd=Data(count:v.2*4)
 let m=G.variable(with:zd,shape:sh,dataType:.float32,name:nil),s=G.variable(with:zd,shape:sh,dataType:.float32,name:nil),e=G.variable(with:zd,shape:sh,dataType:.float32,name:nil)
 let g=G.multiplication(gr[v.1]!,clip,name:nil)
 let nm=G.addition(G.multiplication(m,K(0.9),name:nil),G.multiplication(g,K(0.1),name:nil),name:nil)
 let ns=G.addition(G.multiplication(s,K(0.999),name:nil),G.multiplication(G.square(with:g,name:nil),K(0.001),name:nil),name:nil)
 let ru=G.reshape(lr,shape:[],name:nil),r1=G.reshape(t1,shape:[],name:nil),r2=G.reshape(t2,shape:[],name:nil),ed=G.reshape(emaD,shape:[],name:nil)
 var st=G.division(G.division(nm,r1,name:nil),G.addition(G.squareRoot(with:G.division(ns,r2,name:nil),name:nil),K(1e-7),name:nil),name:nil)
 if v.0.hasSuffix("_w"){st=G.addition(st,G.multiplication(v.1,K(0.02),name:nil),name:nil)}
 let nv=G.subtraction(v.1,G.multiplication(ru,st,name:nil),name:nil)
 let ne=G.addition(G.multiplication(e,ed,name:nil),G.multiplication(nv,G.subtraction(one,ed,name:nil),name:nil),name:nil)
 ops += [G.assign(m,tensor:nm,name:nil),G.assign(s,tensor:ns,name:nil),G.assign(v.1,tensor:nv,name:nil),G.assign(e,tensor:ne,name:nil)]
 emas.append((v.0,e,v.2))}
func td(_ d:[Float],_ s:[Int])->MPSGraphTensorData{MPSGraphTensorData(device:mdev,data:d.withUnsafeBytes{Data($0)},shape:s.map{NSNumber(value:$0)},dataType:.float32)}
try? FileManager.default.createDirectory(atPath:out,withIntermediateDirectories:true)
func save(){let r=G.run(with:q,feeds:[:],targetTensors:emas.map{$0.1},targetOperations:nil)
 for e in emas{var d=[Float](repeating:0,count:e.2);r[e.1]!.mpsndarray().readBytes(&d,strideBytes:nil);try! d.withUnsafeBytes{Data($0)}.write(to:URL(fileURLWithPath:"\(out)/\(e.0).bin"))}}
// prefetch
let lock=NSCondition();var queue:[Batch]=[]
for th in 0..<6{Thread.detachNewThread{var R0=XR(s:UInt64.random(in:1..<UInt64.max));_=th;while true{let b=autoreleasepool{make(&R0)};lock.lock();while queue.count>16{lock.wait()};queue.append(b);lock.broadcast();lock.unlock()}}}
var tw=0.0,tg=0.0;let t0=Date();var al:Float=0,as_:Float=0,cn:Float=0
let lr0:Float=initDir==nil ? 1.5e-3:5e-4
for i in 1...steps{autoreleasepool{
 let q0=Date();lock.lock();while queue.isEmpty{lock.wait()};let b=queue.removeFirst();lock.broadcast();lock.unlock();let q1=Date();tw+=q1.timeIntervalSince(q0)
 let f=Float(i)/Float(steps);let rate=lr0*min(1,Float(i)/100)*(0.5*(1+cos(Float.pi*f))*0.98+0.02)
 let r=G.run(with:q,feeds:[X:td(b.x,[B,S,S,3]),H:td(b.hm,[B,O,O,1]),Z:td(b.sz,[B,O,O,1]),M:td(b.mk,[B,O,O,1]),P:td(b.pm,[B,O,O,1]),lr:td([rate],[1]),t1:td([1-pow(0.9,Float(i))],[1]),t2:td([1-pow(0.999,Float(i))],[1]),emaD:td([min(0.998,Float(i)/Float(i+10))],[1])],targetTensors:[lh,ls],targetOperations:ops)
 var v:Float=0;r[lh]!.mpsndarray().readBytes(&v,strideBytes:nil);al+=v;r[ls]!.mpsndarray().readBytes(&v,strideBytes:nil);as_+=v;cn+=1;tg+=Date().timeIntervalSince(q1)
 if i==20||i%(steps<1000 ? 50:500)==0{print(i,"wait",Int(tw*1000)/i,"gpu",Int(tg*1000)/i,"heat",al/cn,"size",as_/cn,"t",Int(Date().timeIntervalSince(t0)));al=0;as_=0;cn=0}
 if i%2000==0||i==steps{save()}}}
