"""Build local USD props from a private dimension manifest. No Kit or GPU needed."""
import json
import sys
from pathlib import Path
from pxr import Gf, Usd, UsdGeom, UsdPhysics as P

root = Path(sys.argv[1]).resolve()
data = json.loads((root / "rich.json").read_text())
blue, tan, red = (.14, .42, .68), (.65, .45, .25), (.8, .23, .14)


def begin(name):
    global stage
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/Prop").GetPrim())
    return root / (name + ".usda")


def finish(path):
    stage.GetRootLayer().Export(str(path))
    reopened = Usd.Stage.Open(str(path))
    assert reopened.GetDefaultPrim().GetPath() == "/Prop"
    assert any(p.HasAPI(P.CollisionAPI) for p in reopened.Traverse())
    if path.stem == "door":
        hinge = P.RevoluteJoint.Get(reopened, "/Prop/hinge")
        assert hinge.GetUpperLimitAttr().Get() == 85.
        for rel in (hinge.GetBody0Rel(), hinge.GetBody1Rel()):
            assert reopened.GetPrimAtPath(rel.GetTargets()[0]).HasAPI(P.RigidBodyAPI)
    print("Verified", path.name)


def shape(name, pos, size, color=tan):
    path = "/Prop/" + name
    if len(size) == 3:
        obj = UsdGeom.Cube.Define(stage, path)
        obj.CreateSizeAttr(1.)
    else:
        obj = UsdGeom.Cylinder.Define(stage, path)
        obj.CreateRadiusAttr(size[0])
        obj.CreateHeightAttr(size[1])
    obj.AddTranslateOp().Set(Gf.Vec3d(*pos))
    if len(size) == 3:
        obj.AddScaleOp().Set(Gf.Vec3f(*size))
    obj.CreateDisplayColorAttr([color])
    P.CollisionAPI.Apply(obj.GetPrim())


def body(path, mass):
    prim = UsdGeom.Xform.Define(stage, path).GetPrim()
    P.RigidBodyAPI.Apply(prim)
    P.MassAPI.Apply(prim).CreateMassAttr(mass)


path = begin("plate")
shape("disk", (0, 0, .006), (.133, .012), (.84, .9, .95))
finish(path)

path = begin("tray")
shape("bottom", (0, 0, .004), (.24, .20, .008), blue)
for i, sign in enumerate((-1, 1)):
    shape(f"x{i}", (.116 * sign, 0, .034), (.008, .20, .068), blue)
    shape(f"y{i}", (0, .096 * sign, .034), (.224, .008, .068), blue)
finish(path)

# Normalize bottle body diameter to 40 mm for the Panda fingers.
levels = data["levels"]
scale = .020 / levels[0][0]
height = sum(level[1] for level in levels) * scale
assert .10 < height < .20
for i, color in enumerate((blue, red)):
    path = begin(f"bottle{i}")
    body("/Prop", .09)
    z = -height / 2
    for j, (radius, length, *_) in enumerate(levels):
        h = length * scale
        shape(f"level{j}", (0, 0, z + h / 2), (radius * scale, h), color)
        z += h
    finish(path)

# Local +Y runs from the hinge to the handle. Positive yaw opens toward -X.
path = begin("door")
w, h, t = data["front"]
a, b, c = data["handle"]
assert .32 <= w <= .48 and .2 <= h <= .35
body("/Prop/frame", 3.)
body("/Prop/leaf", 1.)
shape("frame/post", (.04, -.025, h / 2), (.04, .04, h + .02))
shape("leaf/panel", (0, w / 2, h / 2 + .01), (t, w, h))
handle = (-b, w - .055, h / 2 + .01)
shape("leaf/grip", handle, (c, c, a), blue)
for i, sign in enumerate((-1, 1)):
    shape(f"leaf/stem{i}", (-b/2, handle[1], handle[2] + sign*(a-c)/2), (b, c, c), blue)
fixed = P.FixedJoint.Define(stage, "/Prop/anchor")
fixed.CreateBody1Rel().SetTargets(["/Prop/frame"])
P.ArticulationRootAPI.Apply(fixed.GetPrim())
joint = P.RevoluteJoint.Define(stage, "/Prop/hinge")
joint.CreateBody0Rel().SetTargets(["/Prop/frame"])
joint.CreateBody1Rel().SetTargets(["/Prop/leaf"])
joint.CreateAxisAttr("Z")
joint.CreateLowerLimitAttr(0.)
joint.CreateUpperLimitAttr(85.)
finish(path)
(root / "geometry.json").write_text(json.dumps(dict(handle=handle, height=height)))
print("USD READY", root, flush=True)
