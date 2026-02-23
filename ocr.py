#!/usr/bin/env python3
"""RapidOCR 기반 운전면허증 개인정보 마스킹 탐지 스크립트"""
import sys
import json
import re

from rapidocr_onnxruntime import RapidOCR

RRN_RE = re.compile(r"(\d{6})\s*[-\-–—~.,:;]\s*(\d{7})")
# 운전면허번호: NN-NN-NNNNNN-NN 형식
LICENSE_RE = re.compile(r"\d{2}[-–]\d{2}[-–]\d{5,6}[-–]\d{2}")

# 주소 판별용 키워드
ADDR_KEYWORDS = [
    "시", "도", "구", "군", "읍", "면", "동", "리",
    "로", "길", "번길", "번지", "아파트", "호",
    "특별시", "광역시", "특별자치",
]
ADDR_REGIONS = [
    "서울", "부산", "대구", "인천", "광주", "대전", "울산", "세종",
    "경기", "강원", "충북", "충남", "전북", "전남", "경북", "경남", "제주",
]
# 주소가 아닌 라벨/키워드 (오탐 방지)
ADDR_EXCLUDE = [
    "주소", "성명", "면허", "운전", "종류", "기간", "조건", "발급",
    "경찰청", "적성검사", "보통", "1종", "2종",
]


def debug(msg):
    print(msg, file=sys.stderr)


def main():
    if len(sys.argv) < 2:
        print(json.dumps({"found": False, "error": "Image path required"}))
        sys.exit(1)

    image_path = sys.argv[1]

    try:
        engine = RapidOCR()
        result, _ = engine(image_path)

        if not result:
            print(json.dumps({"found": False, "regions": []}))
            return

        items = []
        for bbox, text, conf in result:
            items.append({
                "text": text,
                "clean": re.sub(r"\s+", "", text),
                "bbox": bbox,
                "conf": conf,
            })

        # 디버그: 전체 OCR 결과 출력
        debug("=== OCR 결과 ===")
        for i, item in enumerate(items):
            top = min(p[1] for p in item["bbox"])
            left = min(p[0] for p in item["bbox"])
            debug(f"  [{i:2d}] y={top:6.0f} x={left:6.0f} '{item['text']}'")
        debug("================")

        regions = []
        regions.extend(find_rrn_regions(items))
        regions.extend(find_license_regions(items))
        regions.extend(find_address_regions(items))

        print(json.dumps({"found": len(regions) > 0, "regions": regions}))
    except Exception as e:
        print(json.dumps({"found": False, "error": str(e)}))
        sys.exit(1)


def bbox_to_rect(bbox, padding=10):
    """4점 바운딩 박스를 {x, y, w, h} 사각형으로 변환"""
    xs = [p[0] for p in bbox]
    ys = [p[1] for p in bbox]
    left, right = min(xs), max(xs)
    top, bottom = min(ys), max(ys)
    return {
        "x": float(left - padding),
        "y": float(top - padding),
        "w": float(right - left + padding * 2),
        "h": float(bottom - top + padding * 2),
    }


def find_rrn_regions(items):
    """주민등록번호 뒷 7자리 중 앞 1자리 제외, 나머지 6자리 마스킹 영역"""
    # 전략 1: 단일 텍스트 블록
    for item in items:
        m = RRN_RE.search(item["clean"])
        if not m:
            continue

        bbox = item["bbox"]
        xs = [p[0] for p in bbox]
        ys = [p[1] for p in bbox]
        left, right = min(xs), max(xs)
        top, bottom = min(ys), max(ys)

        total_len = len(item["clean"])
        # 6자리 + 구분자 + 보존할 1자리 = 8자리 이후부터 마스킹
        mask_start_idx = m.start() + 8
        ratio = mask_start_idx / total_len if total_len else 0.57

        mask_left = left + (right - left) * ratio
        p = 10
        return [{
            "x": float(mask_left - p),
            "y": float(top - p),
            "w": float(right - mask_left + p * 2),
            "h": float(bottom - top + p * 2),
        }]

    # 전략 2: 인접 블록 조합
    for i in range(len(items)):
        for j in range(i + 1, min(i + 4, len(items))):
            combined = items[i]["clean"] + items[j]["clean"]
            m = RRN_RE.search(combined)
            if not m:
                continue

            bbox = items[j]["bbox"]
            xs = [p[0] for p in bbox]
            ys = [p[1] for p in bbox]
            left, right = min(xs), max(xs)
            top, bottom = min(ys), max(ys)
            text_len = len(items[j]["clean"])

            skip = 1
            if items[j]["clean"].startswith("-") or items[j]["clean"].startswith("–"):
                skip = 2
            ratio = skip / text_len if text_len else 0.14

            mask_left = left + (right - left) * ratio
            p = 10
            return [{
                "x": float(mask_left - p),
                "y": float(top - p),
                "w": float(right - mask_left + p * 2),
                "h": float(bottom - top + p * 2),
            }]

    return []


def find_license_regions(items):
    """운전면허번호 (NN-NN-NNNNNN-NN) 전체 마스킹 영역"""
    for item in items:
        if LICENSE_RE.search(item["clean"]):
            return [bbox_to_rect(item["bbox"])]

    # 인접 블록 조합
    for i in range(len(items)):
        for j in range(i + 1, min(i + 3, len(items))):
            combined = items[i]["clean"] + items[j]["clean"]
            if LICENSE_RE.search(combined):
                all_xs = [p[0] for it in (items[i], items[j]) for p in it["bbox"]]
                all_ys = [p[1] for it in (items[i], items[j]) for p in it["bbox"]]
                p = 10
                return [{
                    "x": float(min(all_xs) - p),
                    "y": float(min(all_ys) - p),
                    "w": float(max(all_xs) - min(all_xs) + p * 2),
                    "h": float(max(all_ys) - min(all_ys) + p * 2),
                }]

    return []


def is_not_address_content(text):
    """주소 내용이 아닌 라벨/키워드인지 판별"""
    clean = re.sub(r"\s+", "", text).rstrip(":").rstrip("：")
    # 정확히 라벨과 일치
    if any(clean == exc for exc in ADDR_EXCLUDE):
        return True
    # 주민번호/면허번호 패턴
    if RRN_RE.search(clean) or LICENSE_RE.search(clean):
        return True
    return False


def find_address_regions(items):
    """주소 텍스트 전체 마스킹 영역.

    전략 1: "주소" 라벨을 찾고, 라벨~다음 섹션 사이 y범위의 텍스트를 수집
    전략 2: 키워드 기반 폴백
    """
    # ── 전략 1: "주소" 라벨 위치 기반 ──
    label = None
    for item in items:
        clean = item["clean"].rstrip(":").rstrip("：")
        if "주소" in clean and len(clean) <= 4:
            label = item
            break

    if label:
        debug(f"[주소] 라벨 발견: '{label['text']}'")

        label_ys = [p[1] for p in label["bbox"]]
        label_top = min(label_ys)
        label_bottom = max(label_ys)
        label_height = label_bottom - label_top

        # 다음 섹션 라벨의 y좌표 → 주소 영역 하한
        next_section_y = float("inf")
        section_keywords = ["면허", "종류", "기간", "조건", "발급", "면허번호", "적성"]
        for item in items:
            if item is label:
                continue
            item_top = min(p[1] for p in item["bbox"])
            # 라벨보다 아래에 있는 섹션 키워드
            if item_top > label_bottom:
                if any(sk in item["clean"] for sk in section_keywords):
                    next_section_y = min(next_section_y, item_top)

        debug(f"[주소] y범위: {label_top:.0f} ~ {next_section_y:.0f}")

        # 주소 y범위 내 모든 텍스트 수집 (라벨·번호 패턴 제외)
        regions = []
        for item in items:
            if item is label:
                continue
            if is_not_address_content(item["text"]):
                continue

            item_top = min(p[1] for p in item["bbox"])

            # 라벨과 같은 줄 ~ 다음 섹션 전
            in_range = (
                item_top >= label_top - label_height * 0.5
                and item_top < next_section_y
            )

            if in_range:
                debug(f"[주소] 마스킹 대상: '{item['text']}' (y={item_top:.0f})")
                regions.append(bbox_to_rect(item["bbox"]))

        if regions:
            return regions

        debug("[주소] 라벨 기반 매칭 실패 → 키워드 폴백")
    else:
        debug("[주소] '주소' 라벨 미발견 → 키워드 폴백")

    # ── 전략 2: 주민등록번호 위치 기반 레이아웃 추정 ──
    # 한국 운전면허증은 주민번호 바로 아래에 주소가 위치함
    rrn_item = None
    for item in items:
        if RRN_RE.search(item["clean"]):
            rrn_item = item
            break

    if rrn_item:
        rrn_ys = [p[1] for p in rrn_item["bbox"]]
        rrn_xs = [p[0] for p in rrn_item["bbox"]]
        rrn_top = min(rrn_ys)
        rrn_bottom = max(rrn_ys)
        rrn_left = min(rrn_xs)
        rrn_right = max(rrn_xs)
        rrn_height = rrn_bottom - rrn_top

        # 주소 시작: 주민번호 바로 아래
        addr_top = rrn_bottom + rrn_height * 0.3

        # 주소 끝: 다음 날짜 패턴이 있으면 그 직전까지
        next_field_y = float("inf")
        for item in items:
            item_top = min(p[1] for p in item["bbox"])
            if item_top > addr_top:
                # 날짜 패턴 (YYYY-MM-DD, YYYY.MM.DD 등)
                if re.search(r"\d{4}[-./]\d{2}", item["clean"]):
                    next_field_y = min(next_field_y, item_top)

        addr_bottom = (
            next_field_y - rrn_height * 0.3
            if next_field_y < float("inf")
            else addr_top + rrn_height * 5
        )

        if addr_bottom > addr_top:
            debug(
                f"[주소] 레이아웃 추정: y={addr_top:.0f}~{addr_bottom:.0f}, "
                f"x={rrn_left:.0f}~{rrn_right:.0f}"
            )
            return [{
                "x": float(rrn_left - 20),
                "y": float(addr_top),
                "w": float(rrn_right - rrn_left + 40),
                "h": float(addr_bottom - addr_top),
            }]

    # ── 전략 3: 키워드 기반 폴백 ──
    regions = []
    for item in items:
        clean = item["clean"]
        if len(clean) < 3:
            continue
        if is_not_address_content(item["text"]):
            continue

        keyword_count = sum(1 for kw in ADDR_KEYWORDS if kw in clean)
        has_region = any(r in clean for r in ADDR_REGIONS)

        if keyword_count >= 2 or (has_region and keyword_count >= 1):
            debug(f"[주소] 키워드 매칭: '{item['text']}'")
            regions.append(bbox_to_rect(item["bbox"]))

    return regions


if __name__ == "__main__":
    main()
