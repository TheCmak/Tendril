"""STEP in, tessellation with face ids, and B-rep out (OpenCascade)."""
import numpy as np
from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Fuse
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import (BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon,
                                BRepBuilderAPI_MakeSolid, BRepBuilderAPI_MakeWire)
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepGProp import BRepGProp
from OCP.BRepLib import BRepLib
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
from OCP.GCPnts import GCPnts_QuasiUniformDeflection
from OCP.GeomAbs import GeomAbs_SurfaceType as ST
from OCP.gp import gp_Dir, gp_Pln, gp_Pnt, gp_Vec
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_ReturnStatus
from OCP.Interface import Interface_Static
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCP.STEPControl import STEPControl_Reader, STEPControl_StepModelType, STEPControl_Writer
from OCP.TopAbs import TopAbs_Orientation, TopAbs_ShapeEnum as SE
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Compound, TopoDS_Shell

NAMES = {ST.GeomAbs_Plane: "Plane", ST.GeomAbs_Cylinder: "Cylinder", ST.GeomAbs_Cone: "Cone",
         ST.GeomAbs_Sphere: "Sphere", ST.GeomAbs_Torus: "Torus"}


def explore(shape, kind, cast):
    out, ex = [], TopExp_Explorer(shape, kind)
    while ex.More():
        out.append(cast(ex.Current()))
        ex.Next()
    return out


def solids(shape):
    return explore(shape, SE.TopAbs_SOLID, TopoDS.Solid)


def faces(shape):
    return explore(shape, SE.TopAbs_FACE, TopoDS.Face)


def read_step(path):
    r = STEPControl_Reader()
    if r.ReadFile(str(path)) != IFSelect_ReturnStatus.IFSelect_RetDone:
        raise ValueError("Not a readable STEP file.")
    r.TransferRoots()
    s = r.OneShape()
    if s is None or s.IsNull():
        raise ValueError("The STEP file has no geometry.")
    if not solids(s):
        raise ValueError("The STEP file has no solid bodies, only surfaces or curves. Export it as a solid.")
    return s


def fuse(shape):
    """One clean volume from a multi-body file. Left alone, shared regions would count as empty."""
    bodies = solids(shape)
    if len(bodies) < 2:
        return shape
    vols = [volume(b) for b in bodies]
    out = bodies[0]
    for b in bodies[1:]:
        op = BRepAlgoAPI_Fuse(out, b)
        if not op.IsDone():
            raise ValueError("The bodies in this file could not be merged. Merge them in CAD and export again.")
        out = op.Shape()
    if not solids(out) or not max(vols) * 0.999 <= volume(out) <= sum(vols) * 1.001 or not valid(out):
        raise ValueError("The bodies in this file could not be merged cleanly. Merge them in CAD and export again.")
    return out


def write_step(shape, path):
    w = STEPControl_Writer()
    Interface_Static.SetCVal_s("write.step.schema", "AP214IS")
    w.Transfer(shape, STEPControl_StepModelType.STEPControl_AsIs)
    if w.Write(str(path)) != IFSelect_ReturnStatus.IFSelect_RetDone:
        raise RuntimeError("STEP export failed.")


def volume(shape):
    p = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, p)
    return abs(p.Mass())


def bounds(shape):
    b = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, b, False, False)
    lo, hi = b.CornerMin(), b.CornerMax()
    return np.array([[lo.X(), lo.Y(), lo.Z()], [hi.X(), hi.Y(), hi.Z()]])


def tessellate(shape, tol):
    """verts (n,3), tris (m,3), tri->face id. Vertices are not shared between faces."""
    BRepMesh_IncrementalMesh(shape, tol, False, 0.25, True)
    V, T, F, base = [], [], [], 0
    for fi, f in enumerate(faces(shape)):
        loc = TopLoc_Location()
        tr = BRep_Tool.Triangulation_s(f, loc)
        if tr is None:
            continue
        m = loc.Transformation()
        v = np.array([(p.X(), p.Y(), p.Z()) for p in (tr.Node(i + 1).Transformed(m) for i in range(tr.NbNodes()))])
        t = np.array([tr.Triangle(i + 1).Get() for i in range(tr.NbTriangles())]) - 1
        if f.Orientation() == TopAbs_Orientation.TopAbs_REVERSED:
            t = t[:, ::-1]
        V.append(v); T.append(t + base); F.append(np.full(len(t), fi))
        base += len(v)
    return np.concatenate(V), np.concatenate(T).astype(np.int32), np.concatenate(F).astype(np.int32)


def merge(V, T, tol=1e-5):
    q = np.round(V / tol).astype(np.int64)
    _, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    T = inv.ravel()[T]
    ok = (T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])
    return V[first], T[ok].astype(np.int32)


def face_info(shape):
    out = []
    for i, f in enumerate(faces(shape)):
        s = BRepAdaptor_Surface(f)
        p = GProp_GProps()
        BRepGProp.SurfaceProperties_s(f, p)
        c = p.CentreOfMass()
        d = dict(id=i, type=NAMES.get(s.GetType(), "Freeform"), area=p.Mass(), center=[c.X(), c.Y(), c.Z()])
        rev = -1 if f.Orientation() == TopAbs_Orientation.TopAbs_REVERSED else 1
        if s.GetType() == ST.GeomAbs_Plane:
            pl = s.Plane()
            n = pl.Axis().Direction()
            k = rev * (1 if pl.Direct() else -1)
            d["normal"] = [k * n.X(), k * n.Y(), k * n.Z()]
        elif s.GetType() in (ST.GeomAbs_Cylinder, ST.GeomAbs_Cone):
            g = s.Cylinder() if s.GetType() == ST.GeomAbs_Cylinder else s.Cone()
            a, o = g.Axis().Direction(), g.Axis().Location()
            d.update(axis=[a.X(), a.Y(), a.Z()], origin=[o.X(), o.Y(), o.Z()],
                     radius=g.Radius() if s.GetType() == ST.GeomAbs_Cylinder else g.RefRadius())
        out.append(d)
    return out


def edge_lines(shape, tol):
    segs, seen = [], set()
    for e in explore(shape, SE.TopAbs_EDGE, TopoDS.Edge):
        if BRep_Tool.Degenerated_s(e):
            continue
        try:
            q = GCPnts_QuasiUniformDeflection(BRepAdaptor_Curve(e), tol)
            P = [(p.X(), p.Y(), p.Z()) for p in (q.Value(i + 1) for i in range(q.NbPoints()))]
        except Exception:
            continue
        key = [tuple(np.round(p, 4)) for p in (P[0], P[len(P) // 2], P[-1])]
        key = tuple(sorted(key)) + (len(P),)
        if key in seen:  # every edge is visited once per adjacent face
            continue
        seen.add(key)
        for a, b in zip(P[:-1], P[1:]):
            segs += [a, b]
    return np.array(segs, np.float32).reshape(-1, 3)


# ---------------------------------------------------------------- building
def _compound(items):
    c, b = TopoDS_Compound(), BRep_Builder()
    b.MakeCompound(c)
    for s in items:
        b.Add(c, s)
    return c


def extrude_common(shape, polys, axis, lo, hi):
    """Prisms of 2D polygons (lists of rings; first is outer) along `axis`, intersected with the part."""
    o1, o2 = [a for a in range(3) if a != axis]
    vec = [0.0, 0.0, 0.0]
    vec[axis] = float(hi - lo)

    def wire(ring):
        mp = BRepBuilderAPI_MakePolygon()
        for p in ring:
            q = [0.0, 0.0, 0.0]
            q[axis], q[o1], q[o2] = float(lo), float(p[0]), float(p[1])
            mp.Add(gp_Pnt(*q))
        mp.Close()
        return mp.Wire()

    nrm = [0.0, 0.0, 0.0]
    nrm[axis] = 1.0
    org = [0.0, 0.0, 0.0]
    org[axis] = float(lo)
    prisms = []
    for rings in polys:
        mf = BRepBuilderAPI_MakeFace(gp_Pln(gp_Pnt(*org), gp_Dir(*nrm)), wire(rings[0]), True)
        for r in rings[1:]:
            mf.Add(TopoDS.Wire(wire(r).Reversed()))
        f = mf.Face()
        from OCP.ShapeFix import ShapeFix_Face
        fx = ShapeFix_Face(f)
        fx.FixOrientation()
        prisms.append(BRepPrimAPI_MakePrism(fx.Face(), gp_Vec(*vec)).Shape())
    parts = []
    for p in prisms:
        op = BRepAlgoAPI_Common(shape, p)
        if not op.IsDone():
            raise RuntimeError("CAD intersection failed.")
        parts += solids(op.Shape())
    if not parts:
        raise RuntimeError("CAD intersection is empty.")
    return _compound(parts) if len(parts) > 1 else parts[0]


def mesh_to_solid(V, T):
    """Closed triangle mesh -> B-rep solid; coplanar triangles become single planar faces."""
    B = BRep_Builder()
    pts = [gp_Pnt(*map(float, p)) for p in V]
    from OCP.TopoDS import TopoDS_Vertex
    vs = []
    for p in pts:
        v = TopoDS_Vertex()
        B.MakeVertex(v, p, 1e-6)
        vs.append(v)
    edges = {}

    def edge(a, b):
        k = (a, b) if a < b else (b, a)
        if k not in edges:
            edges[k] = BRepBuilderAPI_MakeEdge(vs[k[0]], vs[k[1]]).Edge()
        e = edges[k]
        return e if a < b else TopoDS.Edge(e.Reversed())

    sh = TopoDS_Shell()
    B.MakeShell(sh)
    for a, b, c in T.tolist():
        n = np.cross(V[b] - V[a], V[c] - V[a])
        ln = np.linalg.norm(n)
        if ln < 1e-14:
            raise RuntimeError("Degenerate triangle in result mesh.")
        w = BRepBuilderAPI_MakeWire(edge(a, b), edge(b, c), edge(c, a)).Wire()
        f = BRepBuilderAPI_MakeFace(gp_Pln(pts[a], gp_Dir(*(n / ln))), w, True)
        B.Add(sh, f.Face())
    sh.Closed(True)
    u = ShapeUpgrade_UnifySameDomain(sh, True, True, False)
    u.SetLinearTolerance(1e-4)
    u.SetAngularTolerance(1e-3)
    u.Build()
    shells = explore(u.Shape(), SE.TopAbs_SHELL, TopoDS.Shell)
    out = []
    for s in shells:
        sol = BRepBuilderAPI_MakeSolid(s).Solid()
        BRepLib.OrientClosedSolid_s(sol)
        out.append(sol)
    return _compound(out) if len(out) > 1 else out[0]


def valid(shape):
    return BRepCheck_Analyzer(shape).IsValid()
