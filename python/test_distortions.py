"""distortions.py 성질 검사: python test_distortions.py  (data/splits.json 필요)"""
import numpy as np, cv2
import distortions as D
from preprocess import preprocess_image
import dataset

ok = lambda c, msg: print(("PASS " if c else "FAIL ") + msg) or c
res = []
splits = dataset.load_splits()
iid = splits["dev_initial"][0]
img = preprocess_image(dataset.image_path(splits["images_dir"], iid))
orig = img.copy()

outs = {n: D.apply(n, img, iid) for n in D.DISTORTION_NAMES}
res.append(ok(np.array_equal(img, orig), "입력 이미지 수정되지 않음"))
res.append(ok(all(o.shape == (128,128) and o.dtype == np.float64 and o.min() >= 0 and o.max() <= 1 for o in outs.values()), "모든 출력 128×128 float64, [0,1]"))
res.append(ok(np.array_equal(outs["identity"], img), "identity == 입력"))

# brightness
d = outs["brightness_plus"] - img; m = img <= 0.9
res.append(ok(np.allclose(d[m], 0.1, atol=1e-15) and np.all(outs["brightness_plus"][~m] == 1.0), "brightness_plus: +0.1, 넘치면 1"))
d = outs["brightness_minus"] - img; m = img >= 0.1
res.append(ok(np.allclose(d[m], -0.1, atol=1e-15) and np.all(outs["brightness_minus"][~m] == 0.0), "brightness_minus: −0.1,모자라면 0"))

# noise
for name, s in (("noise_002", .02), ("noise_005", .05)):
    a = D.apply(name, img, iid); b = D.apply(name, img, iid)
    z = (a - img); m = (a > 0) & (a < 1)
    res.append(ok(np.array_equal(a, b) and abs(z[m].std() - s) / s < 0.05, f"{name}: 재현 가능, 실측 σ={z[m].std():.4f}"))
z2 = D.standard_normal_pattern(iid, (128,128))
m = (outs["noise_005"] > 0) & (outs["noise_005"] < 1) & (outs["noise_002"] > 0) & (outs["noise_002"] < 1)
res.append(ok(np.allclose((outs["noise_005"]-img)[m], 2.5*(outs["noise_002"]-img)[m], atol=1e-12), "noise_002/005 같은 패턴, 강도만 2.5배"))
other = splits["dev_initial"][1]
res.append(ok(not np.array_equal(D.standard_normal_pattern(iid,(4,4)), D.standard_normal_pattern(other,(4,4))), "이미지마다 다른 noise 패턴"))
res.append(ok(D.image_seed("100075") == 100075 and D.image_seed("img_001") == D.image_seed("img_001"), "image_seed 결정적"))

# blur
for name, s in (("blur_2", 2), ("blur_4", 4)):
    ref = cv2.GaussianBlur(img, (25,25), s, s, borderType=cv2.BORDER_REFLECT_101)
    res.append(ok(np.allclose(outs[name], ref, atol=1e-15), f"{name}: cv2.GaussianBlur(25×25, σ={s}) 일치"))
gvar = lambda x: np.var(np.diff(x, axis=1))
res.append(ok(gvar(img) > gvar(outs["blur_2"]) > gvar(outs["blur_4"]), "blur 강도 증가 → 고주파 감소"))

# shift
for name, dx in (("shift_4", 4), ("shift_8", 8)):
    o = outs[name]
    M = np.float64([[1,0,dx],[0,1,0]])
    ref = cv2.warpAffine(img, M, (128,128), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101)
    res.append(ok(np.array_equal(o[:, dx:], img[:, :-dx]) and np.array_equal(o, ref), f"{name}: 오른쪽 {dx}px, cv2.warpAffine(REFLECT_101)과 동일"))
    res.append(ok(np.array_equal(o[:, :dx], img[:, dx:0:-1]), f"{name}: 왼쪽 경계 = REFLECT_101 반사 (경계 픽셀 미중복)"))

# rotation
const = np.full((128,128), 0.37)
res.append(ok(np.allclose(D.apply("rotation_5", const, iid), 0.37, atol=1e-12), "rotation: 상수 영상 불변 (반사 경계로 빈 영역 없음)"))
pt = np.zeros((128,128)); pt[63:65, 100:102] = 1.0   # 중심 오른쪽의 점
r = D.apply("rotation_5", pt, iid); yy, xx = np.unravel_index(np.argmax(r), r.shape)
res.append(ok(yy < 63, f"rotation: 양의 각도 = 화면상 반시계 (오른쪽 점이 위로 이동, y={yy})"))
c = (127/2)
ang = np.degrees(np.arctan2(c - (r*np.indices(r.shape)[0]).sum()/r.sum(), (r*np.indices(r.shape)[1]).sum()/r.sum() - c))
res.append(ok(abs(ang - 5) < 0.5, f"rotation: 질량중심으로 측정한 회전각 {ang:.2f}°"))

# unknown name
try: D.apply("foo", img, iid); res.append(ok(False, "알 수 없는 변형 거부"))
except NotImplementedError: res.append(ok(True, "알 수 없는 변형 거부"))

print(f"\n{sum(res)}/{len(res)} passed"); raise SystemExit(0 if all(res) else 1)
