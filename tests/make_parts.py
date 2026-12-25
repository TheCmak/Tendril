"""Writes the sample STEP parts used by the tests and the app's 'sample' button."""
import sys
sys.path.insert(0, ".")
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.gp import gp_Ax2, gp_Pnt, gp_Dir
from topopt.cad import write_step
box = lambda x, y, z, a, b, c: BRepPrimAPI_MakeBox(gp_Pnt(x, y, z), a, b, c).Shape()
cyl = lambda p, d, r, h: BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(*p), gp_Dir(*d)), r, h).Shape()
cut = lambda a, b: BRepAlgoAPI_Cut(a, b).Shape()
# wall bracket: 90 x 30 x 60, two bolt holes through the back, one load bore at the tip
s = BRepAlgoAPI_Fuse(box(0, 0, 0, 8, 30, 60), box(8, 0, 20, 82, 30, 40)).Shape()
s = box(0, 0, 0, 90, 30, 60)
for z in (10, 50):
    s = cut(s, cyl((-1, 15, z), (1, 0, 0), 2.75, 10))
    s = cut(s, cyl((8, 15, z), (1, 0, 0), 5.5, 90))
s = cut(s, cyl((78, -1, 30), (0, 1, 0), 5, 40))
write_step(s, "samples/wall_bracket.step")
write_step(box(0, 0, 0, 100, 10, 40), "samples/beam.step")
