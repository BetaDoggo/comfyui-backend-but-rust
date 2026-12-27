"""Records ComfyUI's simple nodes, which `comfy-server` has its own versions of (`src/nodes/stock.rs`):

* `crates/comfy-server/src/nodes/stock_nodes.json`: their `/object_info` entries, for the classes already in that file.
* `crates/comfy-server/tests/fixtures/simple_nodes.json`: what ComfyUI's code gives for small made-up inputs, which the
  `simple_nodes` test compares ours with. Long outputs keep every n-th value.

Usage, from anywhere, with ComfyUI's Python: python snapshot_simple_nodes.py [--schemas]
`--schemas` rewrites the entries too. Needs SWARM_DIR (for the SwarmInput* nodes) or, for the outputs alone, COMFY_DIR.
No model is loaded, and it runs on the CPU.
"""
import asyncio, base64, importlib, io, json, os, sys, tempfile, types

HERE = os.path.dirname(os.path.abspath(__file__))
SERVER = os.path.join(HERE, "..", "crates", "comfy-server")
sys.path.insert(0, os.path.join(HERE, "..", "..", "tools"))
import comfy_env

SCHEMAS = "--schemas" in sys.argv
comfy_env.use_comfy(chdir=True)
sys.argv = ["snapshot", "--cpu"]
import comfy.options
comfy.options.enable_args_parsing()
import numpy as np
import torch
from PIL import Image
import folder_paths
import nodes
asyncio.run(nodes.init_builtin_extra_nodes())
import server  # noqa: F401  (some nodes look for it)

STOCK = os.path.join(SERVER, "src", "nodes", "stock_nodes.json")
stock = json.load(open(STOCK, encoding="utf-8"))

if SCHEMAS:
    KEYS = ["input", "input_order", "is_input_list", "output", "output_is_list", "output_matchtypes", "output_tooltips", "output_name",
            "display_name", "description", "python_module", "category", "output_node", "search_aliases", "essentials_category", "deprecated", "experimental"]
    package = types.ModuleType("SwarmComfyCommon")
    package.__path__ = [comfy_env.swarm_nodes("SwarmComfyCommon")]
    sys.modules["SwarmComfyCommon"] = package
    swarm = importlib.import_module("SwarmComfyCommon.SwarmInputNodes").NODE_CLASS_MAPPINGS
    for cls in swarm.values():
        cls.RELATIVE_PYTHON_MODULE = "custom_nodes.SwarmComfyCommon"

    def entry(name):
        cls = swarm.get(name) or nodes.NODE_CLASS_MAPPINGS[name]
        if hasattr(cls, "GET_NODE_INFO_V1"):
            info = cls.GET_NODE_INFO_V1()
        else:
            i = cls.INPUT_TYPES()
            info = {"input": i, "input_order": {k: list(v) for k, v in i.items()}, "is_input_list": getattr(cls, "INPUT_IS_LIST", False),
                    "output": list(cls.RETURN_TYPES), "output_is_list": list(getattr(cls, "OUTPUT_IS_LIST", [False] * len(cls.RETURN_TYPES))),
                    "output_name": list(getattr(cls, "RETURN_NAMES", cls.RETURN_TYPES)), "display_name": nodes.NODE_DISPLAY_NAME_MAPPINGS.get(name, name),
                    "description": getattr(cls, "DESCRIPTION", ""), "python_module": getattr(cls, "RELATIVE_PYTHON_MODULE", "nodes"),
                    "category": getattr(cls, "CATEGORY", "sd"), "output_node": bool(getattr(cls, "OUTPUT_NODE", False)),
                    "search_aliases": getattr(cls, "SEARCH_ALIASES", []), "experimental": bool(getattr(cls, "EXPERIMENTAL", False)),
                    "deprecated": bool(getattr(cls, "DEPRECATED", False))}
        info = json.loads(json.dumps({k: info[k] for k in KEYS if info.get(k) not in (None, False)}, default=str))
        for section in ("input", "input_order"):
            info[section].pop("hidden", None)
        # the files of this machine, which the server lists itself
        for key in ("image", "video", "value"):
            for section in info["input"].values():
                if isinstance(section.get(key), list) and isinstance(section[key][0], list):
                    section[key][0] = []
                elif isinstance(section.get(key), list) and "options" in (section[key][1:] or [{}])[0]:
                    section[key][1]["options"] = []
        return info

    stock = {name: entry(name) for name in stock}
    with open(STOCK, "w", encoding="utf-8", newline="\n") as f:
        f.write("{\n" + ",\n".join(f"{json.dumps(k)}: {json.dumps(v, ensure_ascii=False)}" for k, v in stock.items()) + "\n}\n")
    print(len(stock), "schemas")

folder = tempfile.mkdtemp()
for setter in (folder_paths.set_input_directory, folder_paths.set_output_directory, folder_paths.set_temp_directory):
    setter(folder)

# ---------------------------------------------------------------- inputs
rng = np.random.default_rng(20)


def picture(n, h, w, c):
    """Smooth shapes with some noise, in 0..=1."""
    y, x = np.mgrid[0:h, 0:w]
    out = np.zeros((n, h, w, c))
    for f in range(n):
        for k in range(c):
            a, b, p = rng.uniform(1, 5, 3)
            out[f, :, :, k] = 0.5 + 0.38 * np.sin(a * x / w * 3 + p) * np.cos(b * y / h * 3 + f) + rng.uniform(-0.12, 0.12, (h, w))
    return torch.from_numpy(np.clip(out, 0, 1).astype(np.float32))


blob = torch.zeros(1, 30, 40, 1)
blob[:, 8:21, 12:30] = 1.0
blob[:, 6:8, 14:28] = 0.5
BANK = {
    "rgb": picture(2, 13, 17, 3), "rgba": picture(1, 13, 17, 4), "small": picture(1, 9, 11, 3), "small4": picture(1, 9, 11, 4),
    "big": picture(1, 40, 52, 3), "bigref": picture(1, 30, 44, 3), "one": picture(1, 13, 17, 3), "three": picture(3, 13, 17, 3),
    "hdr": picture(2, 13, 17, 3) * 3 - 0.4,
    "m": picture(2, 13, 17, 1)[..., 0], "msmall": picture(1, 9, 11, 1)[..., 0], "one_mask": picture(1, 13, 17, 1)[..., 0], "blob": blob[..., 0],
    "photo": picture(1, 30, 40, 3),
}


def floats(t):
    return base64.b64encode(t.detach().cpu().contiguous().numpy().astype("<f4").tobytes()).decode()


def I(name):
    return {"t": "IMAGE", "bank": name}


def M(name):
    return {"t": "MASK", "bank": name}


def J(ty, v):
    return {"t": "json", "ty": ty, "v": v}


def L(*items):
    return {"t": "list", "v": list(items)}


def python(v):
    if isinstance(v, dict):
        return BANK[v["bank"]].clone() if "bank" in v else [python(x) for x in v["v"]] if v["t"] == "list" else v["v"]
    return v


def nested(inputs, dynamic):
    out = {}
    for k, v in inputs.items():
        parent, _, member = k.partition(".")
        if member:
            group = out.setdefault(parent, {})
            if not isinstance(group, dict):
                group = out[parent] = {parent: group}
            group[member] = v
        else:
            out[k] = {k: v} if k in dynamic else v
    return out


def encode(v, ty):
    if torch.is_tensor(v):
        flat = v.reshape(-1)
        stride = 1
        if flat.numel() > 450:
            stride = flat.numel() // 250 | 1
            while stride % 3 == 0 or any(stride % d == 0 for d in v.shape if d > 1):
                stride += 2
        return {"t": "MASK" if v.ndim == 3 else "IMAGE", "shape": list(v.shape), "stride": stride, "data": floats(flat[::stride])}
    if isinstance(v, (dict, list)):
        return J(ty, v)
    return v


cases = []


def case(cls_name, tol=2e-6, **inputs):
    inputs = {k.replace("__", "."): v for k, v in inputs.items()}
    cls = nodes.NODE_CLASS_MAPPINGS[cls_name]
    info = stock[cls_name]
    # widgets left out take their default, as in a workflow
    dynamic = []
    for section, group in info["input"].items():
        for k, spec in group.items():
            if spec[0] in ("COMFY_DYNAMICCOMBO_V3", "COMFY_AUTOGROW_V3"):
                dynamic.append(k)
            elif k not in inputs and len(spec) > 1 and "default" in spec[1]:
                inputs[k] = J(spec[0], spec[1]["default"]) if isinstance(spec[1]["default"], (dict, list)) else spec[1]["default"]
    lists = info.get("is_input_list")
    given = {k: python(v) for k, v in inputs.items()}
    if lists:
        given = {k: v if isinstance(inputs[k], dict) and inputs[k]["t"] == "list" else [v] for k, v in given.items()}
    given = nested(given, dynamic)
    try:
        if hasattr(cls, "SCHEMA") or hasattr(cls, "GET_NODE_INFO_V1"):
            cls.GET_SCHEMA()
            result = cls.PREPARE_CLASS_CLONE(None).EXECUTE_NORMALIZED(**given).result
        else:
            result = getattr(cls(), cls.FUNCTION)(**given)
            result = result["result"] if isinstance(result, dict) else result
    except Exception as e:
        print(f"  {cls_name}: ComfyUI fails with {type(e).__name__}: {e}")
        cases.append({"class": cls_name, "inputs": inputs, "error": f"{type(e).__name__}: {e}"})
        return
    outputs = []
    for k, v in enumerate(result):
        many = info["output_is_list"][k]
        ty = info["output"][k]
        # the dataset text nodes wrap their result in a list, though they declare none
        if ty == "STRING" and isinstance(v, list) and not many:
            v = v[0]
        outputs.append(L(*[encode(x, ty) for x in v]) if many or (many is None and isinstance(v, list)) else encode(v, ty))
    cases.append({"class": cls_name, "inputs": inputs, "tolerance": tol, "outputs": outputs})


# ---------------------------------------------------------------- values and logic
for ratio in stock["ResolutionSelector"]["input"]["required"]["aspect_ratio"][1]["options"]:
    case("ResolutionSelector", aspect_ratio=ratio, megapixels=1.3, multiple=16)
case("PrimitiveBoundingBox", x=3, y=4, width=50, height=60)
for color in ("#12aBff", "#12aBff80", "red", "#12"):
    case("ColorToRGBInt", color=color)
for a, b in ((True, 1), (0, True), ("", 2), (0, 0.0), ("x", 0.5)):
    case("ComfyAndNode", values__value0=a, values__value1=b)
    case("ComfyOrNode", values__value0=a, values__value1=b)
    case("ComfyNotNode", value=a)
case("ComfyNotNode", value=J("ARRAY", []))
for v in (True, 7, -2.75, " 12 ", "1_000", "3.9", "-4e2", "", "nan", "inf", "abc", "1e400", 1e18):
    case("ComfyNumberConvert", value=v)
for e in ("a + b", "a / b", "a // b", "a % b", "-a // b", "-a % b", "a ** 2 + b", "2 ** -1", "-2 ** 2", "2 ** 3 ** 2", "a > b", "a if a > b else b", "1 if a else 1 / 0", "a or b", "0 or b",
          "a and 0", "0 and 1 / 0", "not a", "1 < 2 < 3", "3 > 2 > 2", "round(2.5)", "round(3.5)", "round(2.675, 2)", "round(a, 1)", "floor(-1.5)", "ceil(1.2)", "sqrt(a)", "log(a)", "log(8, 2)", "log2(8)", "log10(1000)",
          "sin(a) + cos(b) * tan(1)", "min(a, b)", "max(values)", "sum(values)", "values[-1]", "values[0] * 2", "int(3.9) + float(2)", "abs(-3)", "abs(-3.5)", "pow(2, 10)", "7 & 3 | 8", "5 ^ 1", "1 << 4", "~5",
          "0x1F + 1e3", "a / 0", "a % 0.0", "zz + 1", "", "foo(1)", "7.5 // 2", "-7.5 % 2", "a == 7", "a != 7", "True + 1", "(a + b) * (a - b)", "1 +", "values", "sqrt(-1)", "5 % -3", "-5 // 3", "5.5 % -3", ".5 + 1.", "10 ** 40", "9 ** 9 ** 9"):
    case("ComfyMathExpression", 1e-12, expression=e, values__a=7, values__b=2.5)
case("ComfyMathExpression", 1e-12, expression="a*b+c", values__a=3, values__b=4, values__c=True)

# ---------------------------------------------------------------- text
T = "Héllo wORLD's 2nd line\nfoo_bar  baz-qux\t"
case("StringConcatenate", string_a="a", string_b="b", delimiter=", ")
for s, e in ((0, 5), (-6, -1), (3, 1), (2, 999), (-999, 4)):
    case("StringSubstring", string=T, start=s, end=e)
case("StringLength", string="né\U0001F600")
for m in ("UPPERCASE", "lowercase", "Capitalize", "Title Case"):
    case("CaseConverter", string=T, mode=m)
for m in ("Both", "Left", "Right"):
    case("StringTrim", string=" \n\t x y \x1c ", mode=m)
case("StringReplace", string="aXbXX", find="X", replace="--")
case("StringReplace", string="ab", find="", replace="-")
for c in (True, False):
    case("StringContains", string=T, substring="WORLD", case_sensitive=c)
    for m in ("Starts With", "Ends With", "Equal"):
        case("StringCompare", string_a="Hello", string_b="hello" if m != "Ends With" else "LO", mode=m, case_sensitive=c)
for f in ("{a}/{b}/{c}/{d}", "{b:.2f} {a:05d} {c:>8} {{x}}", "{a:,} {b:e} {b:g} {b:%}", "{c!r:^12}|{a:<6}|{a:+d}|{a:x}", "{b:08.3f}|{b:*^12.1f}", "{z}", "{", "}", "{a:s}", "{a:b} {a:#o} {b:.3g} {d:d}", "{c:.2}", "{b:10}|{b:,.2f}|{a:_}"):
    case("StringFormat", f_string=f, values__a=12345, values__b=-1234.5678, values__c="it's", values__d=True)
case("StringFormat", f_string="{a} {b}", values__a=J("DICT", {"x": [1, 2.0, None, "q"]}), values__b=1e20)
R = dict(case_insensitive=False, multiline=False, dotall=False)
for p, s in ((r"\d+", "a12b3"), (r"^foo$", "foo\n"), (r"^b$", "a\nb"), (r"[[\]&~]", "x["), (r"(?P<n>a)(?P=n)", "aa"), (r"a.b", "a\nb"), (r"", "")):
    for flags in (R, dict(case_insensitive=True, multiline=True, dotall=True)):
        case("RegexMatch", string=s, regex_pattern=p, **flags)
for mode in ("First Match", "All Matches", "First Group", "All Groups"):
    for p, g in ((r"(\w)(\d)?", 1), (r"(\w)(\d)?", 2), (r"[a-z]\d", 1), (r"zzz", 1), (r"(x)?b", 1), (r"\b", 0), (r"(\w)(\d)?", 0)):
        case("RegexExtract", string="a1 b c3", regex_pattern=p, mode=mode, group_index=g, **R)
for p, r, s, n in ((r"(\w)(\d)", r"\2\1", "a1 b2 c3", 0), (r"(\w)(\d)", r"<\g<1>>\n", "a1 b2 c3", 2), (r"x*", "-", "abxd", 0), (r"(?P<k>b)", r"[\g<k>]\\", "abc", 0), (r"(a)|b", r"\1!", "ab", 0), (r"$", "E", "a\n", 0), (r"a\Z", "Z", "ba", 0)):
    case("RegexReplace", string=s, regex_pattern=p, replace=r, count=n, **R)
for k in ("a", "b", "c", "d", "e", "zz"):
    case("JsonExtractString", json_string='text {bad} then {"a": 1.50, "b": [1, {"c": null, "s": "it\'s"}], "c": "x", "d": null, "e": true} more', key=k)
case("JsonExtractString", json_string="none", key="a")
D = {"b": 1, "a": [1.5, 1e20, None, True, "é\"\n"], "e": {}, "l": []}
for n in (0, 2):
    case("ConvertDictionaryToString", dictionary=J("DICT", D), indent=n)
    case("ConvertArrayToString", array=J("ARRAY", [1, D]), indent=n)
for c in ("TextToLowercase", "TextToUppercase", "StripWhitespace"):
    case(c, texts=T)
case("TruncateText", texts=T, max_length=7)
case("AddTextPrefix", texts=T, prefix="<")
case("AddTextSuffix", texts=T, suffix=">")
case("ReplaceText", texts=T, find="l", replace="L")
for v in ("text", 3, 2.0, 1e-7, True, J("DICT", D)):
    case("PreviewAny", source=v)

# ---------------------------------------------------------------- images
case("GetImageSize", image=I("rgb"))
METHODS = ("nearest-exact", "bilinear", "area", "bicubic", "lanczos")
for m in METHODS:
    for by in (0.6, 1.7):
        case("ImageScaleBy", image=I("rgb"), upscale_method=m, scale_by=by)
    case("ImageScaleBy", image=I("rgba"), upscale_method=m, scale_by=1.4)
    case("ImageScaleToMaxDimension", image=I("small"), upscale_method=m, largest_size=25)
case("ImageScaleToTotalPixels", image=I("one"), upscale_method="bilinear", megapixels=0.01, resolution_steps=8)
case("FluxKontextImageScale", image=I("one"))
case("FluxKontextImageScale", image=I("photo"))
for m in ("area", "lanczos"):
    for c in ("white", "black"):
        case("ResizeAndPadImage", image=I("one"), target_width=30, target_height=20, padding_color=c, interpolation=m)
case("ResizeImagesByShorterEdge", images=I("one"), shorter_edge=20)
case("ResizeImagesByLongerEdge", images=I("one"), longer_edge=11)
case("ImageCrop", image=I("rgb"), width=8, height=99, x=4, y=50)
case("ImageCropV2", image=I("rgb"), crop_region=J("BOUNDING_BOX", {"x": 2, "y": 3, "width": 6, "height": 5}))
case("CenterCropImages", images=I("one"), width=8, height=6)
for s in (0, 1, 12345678901, 2**32 - 1):
    case("RandomCropImages", images=I("one"), width=5, height=4, seed=s)
for m in ("x-axis: vertically", "y-axis: horizontally"):
    case("ImageFlip", image=I("rgb"), flip_method=m)
for m in ("none", "90 degrees", "180 degrees", "270 degrees"):
    case("ImageRotate", image=I("rgb"), rotation=m)
case("ImageOffset", image=I("rgb"), unit="percent", unit__offset_x=30.0, unit__offset_y=-20.0, repeat_x=2, repeat_y=1)
case("ImageOffset", image=I("rgb"), unit="pixels", unit__offset_x=-5, unit__offset_y=40, repeat_x=1, repeat_y=3)
for f in (0, 4, 40):
    case("ImagePadForOutpaint", image=I("rgb"), left=3, top=0, right=5, bottom=6, feathering=f)
for style in ({"padding_style": "color", "padding_style__color": "#ff8000", "padding_style__feathering": 0}, {"padding_style": "color", "padding_style__color": "#ff8000", "padding_style__feathering": 5}, {"padding_style": "mirror image"}):
    case("PadImageNode", image=I("rgba"), padding_type="pad dimensions", padding_type__left=20, padding_type__top=0, padding_type__right=3, padding_type__bottom=5, **style)
    case("PadImageNode", image=I("rgb"), padding_type="pad by multiplier", padding_type__multiplier=1.5, **style)
    case("PadImageNode", image=I("rgb"), padding_type="pad to multiple", padding_type__multiple=8, **style)
for d in ("right", "down", "left", "up"):
    for match in (True, False):
        case("ImageStitch", image1=I("rgb"), image2=I("small4"), direction=d, match_image_size=match, spacing_width=3, spacing_color="red" if d == "right" else "white")
case("ImageStitch", image1=I("rgb"), direction="right", match_image_size=True, spacing_width=0, spacing_color="white")
case("EmptyImage", width=4, height=3, batch_size=2, color=0x12AB80)
case("RepeatImageBatch", image=I("rgb"), amount=2)
for im in ("rgb", "rgba"):
    case("ImageInvert", image=I(im))
    case("AdjustBrightness", images=I(im), factor=1.4)
    case("AdjustContrast", images=I(im), factor=1.4)
    case("NormalizeImages", images=I(im), mean=0.4, std=0.3)
    case("ImageAddNoise", image=I(im), seed=2**33 + 5, strength=0.3)
    case("SplitImageChannels", image=I(im))
    for m in ("normal", "multiply", "screen", "overlay", "soft_light", "difference"):
        case("ImageBlend", image1=I(im), image2=I("small" if im == "rgb" else "small4"), blend_factor=0.7, blend_mode=m)
    case("ImageHistogram", image=I(im))
case("ImageBlend", image1=I("rgba"), image2=I("one"), blend_factor=0.4, blend_mode="normal")
for im in (I("rgb"), M("m")):
    case("ImageBlur", image=im, blur_radius=4, sigma=0.8)
    case("ImageSharpen", 5e-6, image=im, sharpen_radius=2, sigma=1.0, alpha=0.5)
case("ImageBlur", image=I("rgb"), blur_radius=0, sigma=1.0)
case("ImageRGBToYUV", image=I("rgb"))
case("ImageYUVToRGB", Y=I("one"), U=I("one"), V=I("one"))
for op in ("erode", "dilate", "open", "close", "gradient", "bottom_hat", "top_hat"):
    for k in (3, 4, 9, 41):
        case("Morphology", image=I("rgb"), operation=op, kernel_size=k)
for lo, hi in ((0.1, 0.3), (0.4, 0.8), (0.05, 0.9)):
    case("Canny", image=I("big"), low_threshold=lo, high_threshold=hi)
for m in stock["PorterDuffImageComposite"]["input"]["required"]["mode"][0 if isinstance(stock["PorterDuffImageComposite"]["input"]["required"]["mode"][0], list) else 1]["options"]:
    case("PorterDuffImageComposite", 2e-5, source=I("small"), source_alpha=M("msmall"), destination=I("one"), destination_alpha=M("one_mask"), mode=m)
SPACES = ["sRGB", "HDR", "HDR ACEScct", "HDR LogC3", "HDR PQ", "linear", "linear ACEScg"]
for a in SPACES:
    for b in SPACES:
        case("ImageColorSpace", 1e-4, image=I("hdr" if a.startswith("linear") else "rgb"), source=a, destination=b)
case("ImageColorSpace", 1e-4, image=I("rgba"), source="sRGB", destination="HDR")
for t in (0.0, 650.0, 2000.0):
    case("ImageSDRToHDR", 1e-5, image=I("rgba"), algorithm="lottes", algorithm__target_luminance=t)
for m in ("reinhard_lab", "mkl_lab", "histogram", "wavelet"):
    tol = 2e-4 if m.endswith("lab") else 5e-6
    for stats in ({"source_stats": "per_frame"}, {"source_stats": "uniform"}, {"source_stats": "target_frame", "source_stats__target_index": 1}):
        case("ColorTransfer", tol, image_target=I("three"), image_ref=I("rgb"), method=m, strength=1.0, **stats)
    case("ColorTransfer", tol, image_target=I("big"), image_ref=I("bigref"), method=m, source_stats="per_frame", strength=0.6)

# ---------------------------------------------------------------- masks and boxes
case("FeatherMask", mask=M("m"), left=3, top=2, right=0, bottom=30)
case("MaskPreview", mask=M("m"))
case("ImageColorToMask", image=I("rgb"), color=0)
for g in (0, 3, -2):
    case("ImageCropToMask", images=I("photo"), masks=M("blob"), width=24, height=32, pad_factor=1.2, grow_mask=g, background="#336699")
case("ImageCropToMask", images=I("one"), masks=M("one_mask"), width=10, height=8, pad_factor=1.0, grow_mask=0, background="#000000")
case("BatchMasksNode", masks__mask0=M("m"), masks__mask1=M("msmall"))
BOX = {"x": 3, "y": 2, "width": 9, "height": 6}
for keep in ("stretch", "pad"):
    case("CropByBBoxes", image=I("rgb"), bboxes=J("BOUNDING_BOX", BOX), output_width=64, output_height=72, padding=1, keep_aspect=keep)
    case("CropByBBoxes", image=I("rgb"), bboxes=J("BOUNDING_BOX", [[BOX, {"x": 10, "y": 8, "width": 4, "height": 4}], [{"x": 90, "y": 90, "width": 4, "height": 4}]]), output_width=64, output_height=64, padding=0, keep_aspect=keep)

# ---------------------------------------------------------------- lists
case("CreateList", inputs__input0=L(1, 2), inputs__input1=L("x"))
for k in (0, -1, 5):
    case("GetItemFromList", list=L("a", "b", "c"), index=k)
case("RebatchImages", images=L(I("three"), I("one"), I("rgb")), batch_size=4)
case("MergeImageLists", images=L(I("rgb"), I("small")))
case("MergeTextLists", texts=L("a", "b"))
case("ImageGrid", images=L(I("three"), I("small"), I("rgba")), columns=2, cell_width=40, cell_height=32, padding=3)
case("ImageDeduplication", images=L(I("rgb"), I("one"), I("one"), I("small"), I("rgb")), similarity_threshold=0.95)
case("ImageDeduplication", images=L(I("rgb"), I("one"), I("one"), I("small"), I("rgb")), similarity_threshold=0.6)
for o in (0, 6, 60):
    case("SplitImageToTileList", image=I("big"), tile_width=20, tile_height=16, overlap=o)
tiles = nodes.NODE_CLASS_MAPPINGS["SplitImageToTileList"].execute(BANK["big"], 20, 16, 6).result[0]
for k, t in enumerate(tiles):
    BANK[f"tile{k}"] = t * (0.8 + 0.02 * k)
for o in (6, 0):
    case("ImageMergeTileList", image_list=L(*[I(f"tile{k}") for k in range(len(tiles))]), final_width=52, final_height=40, overlap=o)

# ---------------------------------------------------------------- files
files = {}


def save(name, tensor, mode):
    data = (tensor * 255).round().byte().numpy()
    buffer = io.BytesIO()
    Image.fromarray(data, mode).save(buffer, "PNG")
    files[name] = base64.b64encode(buffer.getvalue()).decode()
    open(os.path.join(folder, name), "wb").write(buffer.getvalue())


save("strokes.png", BANK["small4"][0], "RGBA")
save("plain.png", BANK["one"][0], "RGB")
for name in ("strokes.png", "plain.png"):
    for c in ("alpha", "red", "green", "blue"):
        case("LoadImageMask", image=name, channel=c)
    case("LoadImageOutput", image=name + " [output]")
case("Painter", image=I("one"), mask="strokes.png [input]", width=64, height=64, bg_color="#000000")
case("Painter", mask="strokes.png [input]", width=64, height=128, bg_color="#336699")
case("Painter", mask="", width=64, height=64, bg_color="#336699")

used = {v["bank"] for c in cases for x in c["inputs"].values() if isinstance(x, dict) for v in ([x] if "bank" in x else x["v"] if x["t"] == "list" else []) if isinstance(v, dict)}
bank = {k: {"shape": list(v.shape), "data": floats(v)} for k, v in BANK.items() if k in used}
path = os.path.join(SERVER, "tests", "fixtures", "simple_nodes.json")
with open(path, "w", encoding="utf-8", newline="\n") as f:
    f.write('{"bank":' + json.dumps(bank) + ',\n"files":' + json.dumps(files) + ',\n"cases":[\n' + ",\n".join(json.dumps(c, ensure_ascii=False) for c in cases) + "\n]}\n")
print(len(cases), "cases,", os.path.getsize(path) // 1024, "KB; without one:", " ".join(sorted(set(stock) - {c["class"] for c in cases})))
