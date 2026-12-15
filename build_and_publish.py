import base64
import json
import os
import re
import subprocess
import time
from pathlib import Path
import requests
from fpdf import FPDF
from fpdf.errors import FPDFException
from google import genai
from google.genai import types

# --- Config from GitHub Secrets ---
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
CF_ACCOUNT_ID = os.environ["CF_ACCOUNT_ID"]
CF_API_TOKEN = os.environ["CF_API_TOKEN"]
GUMROAD_TOKEN = os.environ["GUMROAD_TOKEN"]
GITHUB_REPO = os.environ.get("GITHUB_REPOSITORY", "")

CATALOG_FILE = Path("catalog.json")
COVERS_DIR = Path("covers")
PRODUCTS_DIR = Path("products")
COVERS_DIR.mkdir(exist_ok=True)
PRODUCTS_DIR.mkdir(exist_ok=True)

NICHES = [
    "Solo Real Estate Agent AI Lead Follow-Up & Listing Toolkit",
    "Shopify Store Owner Abandoned Cart & Product Copy Playbook",
    "Freelance Video Editor Client Onboarding & Retention SOP Pack",
    "B2B LinkedIn Cold Outreach & Appointment Setting Prompt Vault",
    "Local Dental & Medical Clinic Patient Reactivation Automation Kit",
    "Etsy Digital Seller SEO, Tagging & Seasonal Launch System",
    "Independent Bookkeeper Monthly Close & Client Reporting SOPs",
    "Podcast Producer Guest Booking, Show Notes & Clips Workflow Pack",
    "SaaS Founder Churn Reduction & Onboarding Email Sequence Vault",
    "Airbnb Superhost Guest Messaging & 5-Star Review Automation Kit",
    "Fitness Coach High-Ticket Consultation & Program Delivery SOP",
    "YouTube Faceless Channel Scriptwriting & Retention Framework",
]

FREE_GEMINI_MODELS = [
    os.environ.get("GEMINI_MODEL", "gemini-3.8-flash"),
    "gemini-3.5-flash-lite",
    "gemini-4-hydrogen",
]


def load_catalog() -> dict:
    if CATALOG_FILE.exists():
        return json.loads(CATALOG_FILE.read_text(encoding="utf-8"))
    return {"published_niches": [], "products": []}


def save_catalog(data: dict) -> None:
    CATALOG_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")


def clean_for_gumroad(text: str) -> str:
    return text.replace("\u2014", "-").replace("\u2013", "-").strip()


def check_response(resp: requests.Response, label: str) -> dict:
    if not resp.ok:
        print(f"[error] {label} ({resp.status_code}): {resp.text}")
        resp.raise_for_status()
    data = resp.json()
    if isinstance(data, dict) and data.get("success") is False:
        raise RuntimeError(f"{label} rejected by Gumroad: {data}")
    return data


def gemini_json(prompt: str) -> dict:
    client = genai.Client(
        api_key=GEMINI_API_KEY,
        http_options=types.HttpOptions(api_version="v1beta"),
    )
    last_err = None
    for model in FREE_GEMINI_MODELS:
        try:
            resp = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.7,
                ),
            )
            return json.loads(resp.text)
        except Exception as e:
            print(f"[warn] Model {model} failed: {e}")
            last_err = e
            time.sleep(1)
    raise RuntimeError(f"All Gemini models failed: {last_err}")


def pick_next_niche(catalog: dict) -> str:
    used = set(catalog["published_niches"])
    for niche in NICHES:
        if niche not in used:
            return niche
    idea = gemini_json(
        f"Invent 1 specific, high-demand B2B/freelancer digital toolkit niche NOT in this list: {list(used)}. "
        'Return JSON: {"niche": "..."}'
    )
    return idea["niche"]


def generate_product_blueprint(niche: str) -> dict:
    prompt = f"""
Create a commercial digital toolkit for the niche: "{niche}".
Return strict JSON with these exact keys:
{{
  "title": "Punchy product title under 65 chars (no em-dashes)",
  "subtitle": "Clear 1-sentence outcome promise",
  "slug": "lowercase-hyphenated-slug",
  "price_cents": 700,
  "suggested_price_cents": 1200,
  "tags": ["tag1", "tag2", "tag3", "tag4", "tag5"],
  "cover_prompt": "Minimalist modern 3D editorial book cover illustration for {niche}, clean dark navy and gold palette, studio lighting, no text",
  "gumroad_html_description": "<p>Hook paragraph</p><h2>What Is Inside</h2><ul><li>Benefit 1</li><li>Benefit 2</li><li>Benefit 3</li><li>Benefit 4</li></ul><h2>Who This Is For</h2><p>Target buyer paragraph</p>",
  "modules": [
    {{"title": "Module 1 Title", "goal": "What this solves"}},
    {{"title": "Module 2 Title", "goal": "What this solves"}},
    {{"title": "Module 3 Title", "goal": "What this solves"}},
    {{"title": "Module 4 Title", "goal": "What this solves"}},
    {{"title": "Module 5 Title", "goal": "What this solves"}},
    {{"title": "Module 6 Title", "goal": "What this solves"}}
  ]
}}
Rules: No em-dashes anywhere. Tags must be 1-2 words lowercase. Use <p>, <h2>, <ul>, <li> only in HTML.
"""
    return gemini_json(prompt)


def generate_module_content(product_title: str, module: dict) -> dict:
    prompt = f"""
You are writing a chapter for the paid toolkit "{product_title}".
Chapter: "{module['title']}" (Goal: {module['goal']}).
Write dense, immediately usable professional material—NOT generic fluff.
Return strict JSON:
{{
  "overview": "2 concise paragraphs explaining the exact execution workflow.",
  "action_checklist": ["Step 1...", "Step 2...", "Step 3...", "Step 4...", "Step 5..."],
  "copy_paste_template": "A full, ready-to-use script, SOP, or AI prompt with [BRACKETED_VARIABLES].",
  "pro_tip": "One non-obvious tactical insight that saves hours or increases revenue."
}}
"""
    return gemini_json(prompt)


def generate_cover_image(prompt: str, out_path: Path) -> Path:
    url = f"https://api.cloudflare.com/client/v4/accounts/{CF_ACCOUNT_ID}/ai/run/@cf/black-forest-labs/flux-1-schnell"
    resp = requests.post(
        url,
        headers={"Authorization": f"Bearer {CF_API_TOKEN}"},
        json={"prompt": prompt, "steps": 4},
        timeout=90,
    )
    data = check_response(resp, "Cloudflare FLUX")
    img_bytes = base64.b64decode(data["result"]["image"])
    out_path.write_bytes(img_bytes)
    return out_path


def build_pdf(blueprint: dict, chapters: list[dict], cover_path: Path, pdf_path: Path) -> Path:
    pdf = FPDF()
    pdf.set_margins(15, 15, 15)
    pdf.set_auto_page_break(auto=True, margin=18)

    pdf.add_font("Body", "", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    pdf.add_font("Body", "B", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
    pdf.add_font("Mono", "", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf")

    def safe_multi(h: float, text: str, **kwargs) -> None:
        txt = str(text or "").strip() or " "
        pdf.set_x(pdf.l_margin)
        try:
            pdf.multi_cell(pdf.epw, h, txt, new_x="LMARGIN", new_y="NEXT", **kwargs)
        except FPDFException:
            pdf.set_x(pdf.l_margin)
            pdf.multi_cell(
                pdf.epw, h, txt, new_x="LMARGIN", new_y="NEXT", wrapmode="CHAR", **kwargs
            )

    pdf.add_page()
    pdf.set_fill_color(15, 23, 42)
    pdf.rect(0, 0, 210, 297, "F")
    pdf.image(str(cover_path), x=35, y=28, w=140)
    pdf.set_y(182)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Body", "B", 20)
    safe_multi(10, blueprint["title"], align="C")
    pdf.ln(4)
    pdf.set_text_color(203, 213, 225)
    pdf.set_font("Body", "", 11.5)
    safe_multi(7, blueprint["subtitle"], align="C")

    for idx, (mod, content) in enumerate(zip(blueprint["modules"], chapters), start=1):
        pdf.add_page()
        pdf.set_fill_color(15, 23, 42)
        pdf.rect(0, 0, 210, 24, "F")
        pdf.set_xy(15, 7)
        pdf.set_text_color(255, 255, 255)
        pdf.set_font("Body", "B", 12)
        pdf.cell(pdf.epw, 10, f"MODULE {idx}: {mod['title']}", new_x="LMARGIN", new_y="NEXT")

        pdf.set_y(32)
        pdf.set_text_color(30, 41, 59)
        pdf.set_font("Body", "", 10.5)
        safe_multi(6.2, content["overview"])
        pdf.ln(4)

        pdf.set_font("Body", "B", 11.5)
        pdf.set_x(pdf.l_margin)
        pdf.cell(pdf.epw, 8, "Execution Checklist", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Body", "", 10)
        for step in content["action_checklist"]:
            safe_multi(6, f"[ ] {step}")
        pdf.ln(4)

        pdf.set_font("Body", "B", 11.5)
        pdf.set_x(pdf.l_margin)
        pdf.cell(pdf.epw, 8, "Copy-Paste Template / Prompt", new_x="LMARGIN", new_y="NEXT")
        pdf.set_fill_color(241, 245, 249)
        pdf.set_font("Mono", "", 8.5)
        safe_multi(5.2, content["copy_paste_template"], fill=True, border=1)
        pdf.ln(5)

        pdf.set_fill_color(254, 249, 195)
        pdf.set_font("Body", "B", 10)
        safe_multi(6, f"PRO TIP: {content['pro_tip']}", fill=True)

    pdf.output(str(pdf_path))
    return pdf_path


def push_cover_for_public_url(cover_path: Path) -> str:
    subprocess.run(["git", "config", "user.name", "AutoPublisher"], check=True)
    subprocess.run(["git", "config", "user.email", "bot@users.noreply.github.com"], check=True)
    subprocess.run(["git", "add", str(cover_path)], check=True)
    subprocess.run(["git", "commit", "-m", f"Add cover {cover_path.name}"], check=False)
    subprocess.run(["git", "push"], check=True)
    time.sleep(5)
    return f"https://raw.githubusercontent.com/{GITHUB_REPO}/main/{cover_path.as_posix()}"


def upload_file_to_gumroad(file_path: Path) -> str:
    file_bytes = file_path.read_bytes()
    presign = requests.post(
        "https://api.gumroad.com/v2/files/presign",
        params={"access_token": GUMROAD_TOKEN},
        data={"filename": file_path.name, "file_size": len(file_bytes)},
        timeout=30,
    )
    pdata = check_response(presign, "Gumroad presign")
    part = pdata["parts"][0]

    s3_put = requests.put(part["presigned_url"], data=file_bytes, timeout=120)
    s3_put.raise_for_status()
    etag = s3_put.headers["ETag"]

    complete = requests.post(
        "https://api.gumroad.com/v2/files/complete",
        params={"access_token": GUMROAD_TOKEN},
        data={
            "upload_id": pdata["upload_id"],
            "key": pdata["key"],
            "parts[][part_number]": part["part_number"],
            "parts[][etag]": etag,
        },
        timeout=30,
    )
    cdata = check_response(complete, "Gumroad complete")
    return cdata["file_url"]


def publish_to_gumroad(blueprint: dict, file_url: str, filename: str, cover_url: str) -> dict:
    title = clean_for_gumroad(blueprint["title"])
    desc = clean_for_gumroad(blueprint["gumroad_html_description"])
    tags = [re.sub(r"[^a-z0-9\- ]", "", t.lower()).strip()[:20] for t in blueprint["tags"][:5]]

    payload = [
        ("native_type", "digital"),
        ("name", title),
        ("price", str(blueprint["price_cents"])),
        ("price_currency_type", "usd"),
        ("customizable_price", "true"),
        ("suggested_price_cents", str(blueprint["suggested_price_cents"])),
        ("description", desc),
    ] + [("tags[]", t) for t in tags if t]

    create = requests.post(
        "https://api.gumroad.com/v2/products",
        params={"access_token": GUMROAD_TOKEN},
        data=payload,
        timeout=30,
    )
    created_product = check_response(create, "Gumroad create product")["product"]
    pid = created_product["id"]

    attach = requests.put(
        f"https://api.gumroad.com/v2/products/{pid}",
        params={"access_token": GUMROAD_TOKEN},
        data=[("files[][url]", file_url), ("files[][name]", filename)],
        timeout=30,
    )
    check_response(attach, "Gumroad attach file")

    for endpoint in ("covers", "thumbnail"):
        r = requests.post(
            f"https://api.gumroad.com/v2/products/{pid}/{endpoint}",
            params={"access_token": GUMROAD_TOKEN},
            data={"url": cover_url},
            timeout=30,
        )
        if not r.ok:
            print(f"[warn] {endpoint} attach returned {r.status_code}: {r.text}")

    enable = requests.put(
        f"https://api.gumroad.com/v2/products/{pid}/enable",
        params={"access_token": GUMROAD_TOKEN},
        timeout=30,
    )
    edata = check_response(enable, "Gumroad enable")
    return edata.get("product") or created_product


def main():
    catalog = load_catalog()
    niche = pick_next_niche(catalog)
    print(f"[1/6] Niche selected: {niche}")

    blueprint = generate_product_blueprint(niche)
    slug = re.sub(r"[^a-z0-9-]+", "-", blueprint["slug"].lower()).strip("-")

    print("[2/6] Generating 6 deep modules...")
    chapters = []
    for mod in blueprint["modules"]:
        chapters.append(generate_module_content(blueprint["title"], mod))
        time.sleep(2)

    print("[3/6] Generating FLUX.1 cover...")
    cover_path = generate_cover_image(blueprint["cover_prompt"], COVERS_DIR / f"{slug}.jpg")
    cover_url = push_cover_for_public_url(cover_path) if GITHUB_REPO else ""

    print("[4/6] Rendering PDF...")
    pdf_path = build_pdf(blueprint, chapters, cover_path, PRODUCTS_DIR / f"{slug}.pdf")

    print("[5/6] Uploading PDF to Gumroad S3...")
    file_url = upload_file_to_gumroad(pdf_path)
    pdf_name = pdf_path.name
    pdf_path.unlink(missing_ok=True)

    print("[6/6] Publishing product live...")
    product = publish_to_gumroad(blueprint, file_url, pdf_name, cover_url)

    catalog["published_niches"].append(niche)
    catalog["products"].append({"id": product["id"], "name": product["name"], "url": product.get("short_url")})
    save_catalog(catalog)
    print(f"DONE! Live URL: {product.get('short_url')}")


if __name__ == "__main__":
    main()
