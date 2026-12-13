"""Conforming triangle cells and shared material sampling (no metric equations)."""
import numpy as np
from scipy.spatial import Delaunay
from collections import defaultdict
from .mesh import sample,correspondence,prepare_tangents


def cells(mesh,budget=200000,hard_angle=45):
    corners=mesh['corners'];h=np.sqrt(mesh['area'].sum()/budget*4/np.sqrt(3))
    # Exact-position seam welding only. Ambiguous (>2) or same-oriented uses excluded.
    _,ids=np.unique(corners.reshape(-1,3),axis=0,return_inverse=True);ids=ids.reshape(-1,3)
    uses=defaultdict(list)
    for f,vs in enumerate(ids):
        for a,b in [(0,1),(1,2),(2,0)]:uses[tuple(sorted((vs[a],vs[b])))].append((f,a,b))
    allowed={};counts={};excluded=defaultdict(int)
    for key,u in uses.items():
        f,a,b=u[0];counts[key]=max(1,int(np.ceil(np.linalg.norm(corners[f,b]-corners[f,a])/h)))
        good=len(u)==2
        if good:
            j,c,d=u[1]
            good=(ids[f,a]==ids[j,d] and mesh['material'][f]==mesh['material'][j] and np.dot(mesh['ng'][f],mesh['ng'][j])>=np.cos(np.deg2rad(hard_angle)) and np.max(np.linalg.norm(mesh['normal_corners'][f,[a,b]]-mesh['normal_corners'][j,[d,c]],axis=1))<1e-4)
        allowed[key]=good
        if not good:excluded['boundary_hard_material_ambiguous']+=1
    barys=[];faces=[];areas=[];edge_uses=defaultdict(list);cellid=0
    for f,tri in enumerate(corners):
        if mesh['area'][f]<=1e-15:continue
        pts=[];keys=[]
        for a in range(3):pts.append(np.eye(3)[a]);keys.append(('v',int(ids[f,a])))
        for a,b in [(0,1),(1,2),(2,0)]:
            key=tuple(sorted((ids[f,a],ids[f,b])));n=counts[key]
            for k in range(1,n):
                v=np.zeros(3);v[a]=1-k/n;v[b]=k/n;pts.append(v)
                kk=k if ids[f,a]<ids[f,b] else n-k
                keys.append(('e',*key,kk) if allowed[key] else ('b',f,a,kk))
        n=max(1,int(np.ceil(np.sqrt(mesh['area'][f]/(h*h)*2))))
        for i in range(1,n):
            for j in range(1,n-i):pts.append(np.array([i,j,n-i-j])/n);keys.append(('i',f,i,j))
        pts=np.array(pts);xy=pts[:,1:];simp=Delaunay(xy).simplices if len(pts)>3 else np.array([[0,1,2]])
        world=pts@tri
        for v in simp:
            area=np.linalg.norm(np.cross(world[v[1]]-world[v[0]],world[v[2]]-world[v[0]]))/2
            if area<1e-16:continue
            barys.append(pts[v].mean(0));faces.append(f);areas.append(area)
            for a,b in [(0,1),(1,2),(2,0)]:
                ka,kb=keys[v[a]],keys[v[b]];key=tuple(sorted((ka,kb)))
                edge_uses[key].append((cellid,np.linalg.norm(world[v[a]]-world[v[b]])))
            cellid+=1
    face=np.array(faces);bary=np.array(barys);area=np.array(areas);pos=np.einsum('ni,nij->nj',bary,corners[face]);edges=[];length=[]
    for uses_ in edge_uses.values():
        if len(uses_)==2:
            i,j=uses_[0][0],uses_[1][0]
            # A shared original vertex pair alone must not reintroduce excluded edges.
            if face[i]!=face[j]:
                common=set(ids[face[i]])&set(ids[face[j]])
                if len(common)!=2 or not allowed.get(tuple(sorted(common)),False):continue
            edges.append((i,j));length.append(uses_[0][1])
    return dict(face=face,bary=bary,area=area,position=pos,edges=np.array(edges,int).reshape(-1,2),interface_length=np.array(length),L=mesh['L'],target_spacing=h,exclusions=dict(excluded))


def fields(reference,meshes,face,bary):
    output={}
    for name,m in meshes.items():
        prepare_tangents(m)
        if name=='gt':f,b=face,bary
        else:
            
            if '_correspondence' not in m:m['_correspondence']=correspondence(reference,m)
            c=m['_correspondence'];f=c['face_map'][face];b=np.zeros_like(bary);np.put_along_axis(b,c['corner_map'][face],bary,axis=1)
        output[name]=sample(m,f,b)[0]
    _,base=sample(reference,face,bary)
    return output,base
