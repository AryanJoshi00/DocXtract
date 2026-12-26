"""Generate the SYNTHETIC labelled test set used to measure DocXtract.

Every company, person, address and number here is invented. GSTINs use the
impossible PAN prefix "ZZZZ" so they can never match a real taxpayer.

Ground truth is recorded at draw time: each entity printed on a page is tagged
by the code that prints it, so labels cannot drift from the document.

Splits
    dev          used to write the first rules (layout family A)
    dev_b        layout family B; held out for the v1 measurement (as "test_unseen"),
                 then used to improve the rules for v2
    test_seen    held out; layout family A with new values and names
    test_fresh   held out; layout family C, written before the v2 rule changes

Run:  python scripts/generate_dataset.py
"""

from __future__ import annotations

import datetime as dt
import json
import random
import shutil
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parents[1]
AS_OF = dt.date(2026, 12, 31)
PAGE_W, PAGE_H = A4
MARGIN = 48

FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("Body", str(FONT_DIR / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("Bold", str(FONT_DIR / "DejaVuSans-Bold.ttf")))


# ---------------------------------------------------------------- entities

@dataclass(frozen=True)
class Ent:
    type: str
    text: str
    value: str


def money_value(amount: Decimal) -> str:
    return str(amount.quantize(Decimal("0.01")))


def indian_group(amount: Decimal, decimals: bool = True) -> str:
    q = amount.quantize(Decimal("0.01"))
    whole, frac = f"{q:.2f}".split(".")
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        whole = ",".join(parts + [tail])
    return f"{whole}.{frac}" if decimals else whole


def money(amount: Decimal, style: str) -> Ent:
    """Print an amount in one of several real-world styles."""
    if style == "plain":
        text = indian_group(amount)
    elif style == "symbol":
        text = f"₹ {indian_group(amount)}"
    elif style == "rs":
        text = f"Rs. {indian_group(amount)}"
    elif style == "inr":
        text = f"INR {amount.quantize(Decimal('0.01'))}"
    elif style == "slash":
        text = f"Rs {indian_group(amount, decimals=False)}/-"
        amount = amount.quantize(Decimal("1"), rounding=ROUND_HALF_UP)
    elif style == "symbol_tight":
        text = f"₹{indian_group(amount, decimals=False)}"
        amount = amount.quantize(Decimal("1"), rounding=ROUND_HALF_UP)
    else:
        raise ValueError(style)
    return Ent("MONEY", text, money_value(amount))


def fmt_date(day: dt.date, style: str) -> str:
    suffix = "th" if 11 <= day.day <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(day.day % 10, "th")
    return {
        "slash": day.strftime("%d/%m/%Y"),
        "dash": day.strftime("%d-%m-%Y"),
        "long": f"{day.day} {day.strftime('%B %Y')}",
        "mon": day.strftime("%d-%b-%Y"),
        "iso": day.isoformat(),
        "dot": day.strftime("%d.%m.%Y"),
        "us_long": f"{day.strftime('%B')} {day.day}, {day.year}",
        "ordinal": f"{day.day}{suffix} {day.strftime('%B %Y')}",
        "short": day.strftime("%d/%m/%y"),
    }[style]


def date(day: dt.date, style: str) -> Ent:
    return Ent("DATE", fmt_date(day, style), day.isoformat())


def impossible_date(rng: random.Random, style: str) -> Ent:
    """A date that does not exist. Its value is the printed text itself."""
    year = rng.choice([2025, 2026])
    d, m = rng.choice([(31, 2), (30, 2), (31, 4), (31, 6), (31, 9), (31, 11)])
    month_name = dt.date(2000, m, 1).strftime("%B")
    text = {
        "slash": f"{d:02d}/{m:02d}/{year}",
        "dash": f"{d:02d}-{m:02d}-{year}",
        "long": f"{d} {month_name} {year}",
        "mon": f"{d:02d}-{month_name[:3]}-{year}",
        "iso": f"{year}-{m:02d}-{d:02d}",
        "dot": f"{d:02d}.{m:02d}.{year}",
        "us_long": f"{month_name} {d}, {year}",
        "ordinal": f"{d}th {month_name} {year}",
        "short": f"{d:02d}/{m:02d}/{year % 100}",
    }[style]
    return Ent("DATE", text, text)


ONES = (
    "Zero One Two Three Four Five Six Seven Eight Nine Ten Eleven Twelve Thirteen "
    "Fourteen Fifteen Sixteen Seventeen Eighteen Nineteen"
).split()
TENS = "x x Twenty Thirty Forty Fifty Sixty Seventy Eighty Ninety".split()


def words(n: int) -> str:
    """Indian-system number words (lakh, crore)."""
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + (f" {ONES[n % 10]}" if n % 10 else "")
    for size, name in ((10_000_000, "Crore"), (100_000, "Lakh"), (1000, "Thousand"), (100, "Hundred")):
        if n >= size:
            rest = n % size
            return f"{words(n // size)} {name}" + (f" {words(rest)}" if rest else "")
    raise AssertionError


def amount_in_words(amount: Decimal) -> str:
    rupees = int(amount)
    paise = int((amount - rupees) * 100)
    text = f"Rupees {words(rupees)}"
    if paise:
        text += f" and {words(paise)} Paise"
    return f"{text} Only"


def gstin(rng: random.Random, state: str, valid: bool = True) -> str:
    alphabet = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    letters = alphabet[10:]
    body = f"{state}ZZZZ{rng.choice(letters)}{rng.randrange(10000):04d}{rng.choice(letters)}1Z"
    total = 0
    for i, ch in enumerate(body):
        product = alphabet.index(ch) * (1 + i % 2)
        total += product // 36 + product % 36
    check = (36 - total % 36) % 36
    if not valid:
        check = (check + rng.randrange(1, 36)) % 36
    return body + alphabet[check]


# ---------------------------------------------------------------- vocabulary

POOLS = {
    "dev": {
        "first": "Aarav Diya Vivaan Ananya Kabir Ishita Rohan Meera Arjun Sneha Farhan Priya".split(),
        "last": "Sharma Iyer Mehta Nair Kulkarni Banerjee Shaikh Reddy Desai Kapoor".split(),
        "core": "Nimbrel Vantora Quillex Saffra Brightmoor Kesaria Orvanta Lumeris".split(),
    },
    "test": {
        "first": "Aditya Kavya Nikhil Tanvi Imran Pooja Siddharth Ritika Joseph Gurpreet".split(),
        "last": "Patil Menon Gupta Chatterjee Pillai Ansari Rao Bhatt D'Souza Gill".split(),
        "core": "Zentavo Marisol Dhruvik Peregrine Halcyon Trivex Suvarna Ambercrest".split(),
    },
    "fresh": {
        "first": "Neha Varun Ayesha Harsh Lavanya Manoj Simran Devendra Anjali Zubin".split(),
        "last": "Joseph Verma Naidu Sen Fernandes Qureshi Hegde Malhotra Das Wadia".split(),
        "core": "Kalvion Meridale Ostrella Pranavi Quorvex Ridgeway Sundial Veltrix".split(),
    },
}
SECTOR = "Components Logistics Textiles Foods Digital Packaging Instruments Furnishings".split()
SUFFIX = ["Pvt Ltd", "Private Limited", "LLP", "Ltd", "Enterprises", "Traders", "Solutions", ""]
CITIES = [("Mumbai", "27"), ("Pune", "27"), ("Bengaluru", "29"), ("Chennai", "33"), ("Ahmedabad", "24")]
STREETS = ["Lantern Road", "Peepal Marg", "Foundry Lane", "Canal Street", "Banyan Cross Road"]
ITEMS = [
    "Steel brackets", "Corrugated cartons", "Design consultation", "Cotton fabric rolls",
    "LED panel fittings", "Annual maintenance", "Printed brochures", "Office chairs",
    "Data entry services", "Courier charges", "Ceramic tiles", "Network cabling",
]


@dataclass
class Party:
    name: str
    street: str
    city: str
    state: str
    pin: str

    @property
    def ent(self) -> Ent:
        return Ent("ORG", self.name, self.name)

    @property
    def address(self) -> str:
        return f"{self.street}, {self.city} {self.pin}"


def party(rng: random.Random, pool: dict) -> Party:
    suffix = rng.choice(SUFFIX)
    name = f"{rng.choice(pool['core'])} {rng.choice(SECTOR)} {suffix}".strip()
    city, state = rng.choice(CITIES)
    return Party(name, f"{rng.randrange(2, 90)} {rng.choice(STREETS)}", city, state,
                 str(rng.randrange(380001, 600099)))


def person(rng: random.Random, pool: dict) -> Ent:
    name = f"{rng.choice(pool['first'])} {rng.choice(pool['last'])}"
    return Ent("PERSON", name, name)


# ---------------------------------------------------------------- drawing

class Sheet:
    """A canvas that remembers which entities it printed."""

    def __init__(self, path: Path):
        self.c = canvas.Canvas(str(path), pagesize=A4, invariant=1)
        self.entities: list[dict] = []
        self.y = PAGE_H - MARGIN

    def _record(self, part) -> str:
        if isinstance(part, Ent):
            self.entities.append({"type": part.type, "text": part.text, "value": part.value})
            return part.text
        return str(part)

    def put(self, x: float, *parts, size: int = 9, bold: bool = False, right: bool = False):
        """Draw parts left to right at the current height. Does not move down."""
        font = "Bold" if bold else "Body"
        text = "".join(self._record(p) for p in parts)
        self.c.setFont(font, size)
        if right:
            self.c.drawRightString(x, self.y, text)
        else:
            self.c.drawString(x, self.y, text)

    def line(self, *parts, x: float = MARGIN, size: int = 9, bold: bool = False, gap: float = 5):
        self.put(x, *parts, size=size, bold=bold)
        self.down(size + gap)

    def down(self, amount: float):
        self.y -= amount
        if self.y < MARGIN:
            self.new_page()

    def new_page(self):
        self.c.showPage()
        self.y = PAGE_H - MARGIN

    def rule(self):
        self.c.line(MARGIN, self.y + 3, PAGE_W - MARGIN, self.y + 3)
        self.down(12)

    def paragraph(self, *parts, size: int = 10):
        """Word-wrap mixed text and entities across the page width."""
        tokens: list[str] = []
        for part in parts:
            tokens.extend(self._record(part).split())
            # keep punctuation glued to the word before it
        merged: list[str] = []
        for tok in tokens:
            if merged and tok in {".", ",", ";", ":"}:
                merged[-1] += tok
            else:
                merged.append(tok)
        row = ""
        self.c.setFont("Body", size)
        for tok in merged:
            trial = f"{row} {tok}".strip()
            if pdfmetrics.stringWidth(trial, "Body", size) > PAGE_W - 2 * MARGIN and row:
                self.c.setFont("Body", size)
                self.c.drawString(MARGIN, self.y, row)
                self.down(size + 4)
                row = tok
            else:
                row = trial
        self.c.setFont("Body", size)
        self.c.drawString(MARGIN, self.y, row)
        self.down(size + 12)

    def save(self):
        self.c.save()


# ---------------------------------------------------------------- content

@dataclass
class Bill:
    number: str | None
    issued: Ent | None
    due: Ent | None
    vendor: Party
    buyer: Party
    contact: Ent
    signatory: Ent
    items: list[tuple[str, int, Decimal, Decimal]]
    subtotal: Decimal
    tax: Decimal
    total: Decimal | None
    words: str | None
    vendor_gstin: str
    buyer_gstin: str


DEFECTS = [
    "none", "total_mismatch", "line_item_mismatch", "none", "tax_mismatch", "words_mismatch",
    "missing_number", "none", "missing_date", "missing_total", "invalid_date", "none",
    "date_order", "future_date", "invalid_gstin", "none",
]
RECEIPT_DEFECTS = [
    "none", "missing_number", "none", "missing_date", "words_mismatch", "none",
    "invalid_date", "missing_total", "none", "future_date",
]
FLAG_FOR = {
    "missing_number": "missing_field",
    "missing_date": "missing_field",
    "missing_total": "missing_field",
}


def random_day(rng: random.Random) -> dt.date:
    return dt.date(2025, 1, 1) + dt.timedelta(days=rng.randrange(690))


def paise(rng: random.Random, low: int, high: int) -> Decimal:
    return Decimal(rng.randrange(low, high)) + Decimal(rng.choice([0, 0, 0, 50, 75])) / 100


def make_bill(rng, pool, number: str, style: str, defect: str, many_items: bool = False) -> Bill:
    vendor, buyer = party(rng, pool), party(rng, pool)
    while buyer.name == vendor.name:
        buyer = party(rng, pool)
    count = rng.randrange(34, 44) if many_items else rng.randrange(1, 6)
    items = []
    for _ in range(count):
        qty, rate = rng.randrange(1, 40), paise(rng, 50, 4000)
        items.append((rng.choice(ITEMS), qty, rate, qty * rate))
    if defect == "line_item_mismatch":
        i = rng.randrange(len(items))
        d, q, r, a = items[i]
        items[i] = (d, q, r, a + Decimal(rng.choice([100, 250, 500, 1000])))
    subtotal = sum((i[3] for i in items), Decimal(0))
    tax = (subtotal * Decimal("0.18")).quantize(Decimal("0.01"), ROUND_HALF_UP)
    if defect == "tax_mismatch":
        tax += Decimal(rng.choice([90, 180, 450]))
    total = subtotal + tax
    if defect == "total_mismatch":
        total += Decimal(rng.choice([-1000, -500, 200, 750, 5000]))
    words_total = total
    if defect == "words_mismatch":
        words_total = total + Decimal(rng.choice([1000, 100, 10000]))

    issued_day = random_day(rng)
    if defect == "future_date":
        issued_day = dt.date(2027, rng.randrange(3, 12), rng.randrange(1, 28))
    due_day = issued_day + dt.timedelta(days=rng.choice([15, 30, 45]))
    if defect == "date_order":
        due_day = issued_day - dt.timedelta(days=rng.randrange(3, 40))
    issued = date(issued_day, style)
    if defect == "invalid_date":
        issued = impossible_date(rng, style)

    ok_gstin = defect != "invalid_gstin"
    return Bill(
        number=None if defect == "missing_number" else number,
        issued=None if defect == "missing_date" else issued,
        due=date(due_day, style),
        vendor=vendor,
        buyer=buyer,
        contact=person(rng, pool),
        signatory=person(rng, pool),
        items=items,
        subtotal=subtotal,
        tax=tax,
        total=None if defect == "missing_total" else total,
        words=None if defect == "missing_total" else amount_in_words(words_total),
        vendor_gstin=gstin(rng, vendor.state, ok_gstin),
        buyer_gstin=gstin(rng, buyer.state),
    )


def number_ent(bill: Bill) -> Ent:
    return Ent("INVOICE_NO", bill.number, bill.number)


def table_row(s: Sheet, cells, xs, bold=False):
    for x, cell in zip(xs, cells, strict=True):
        left = x < 300
        s.put(x, cell, bold=bold, right=not left)
    s.down(15)


# ---------------------------------------------------------------- templates seen in dev

def t_classic(s: Sheet, b: Bill):
    s.line("TAX INVOICE", size=15, bold=True, gap=10)
    top = s.y
    s.line(b.vendor.ent, size=11, bold=True)
    s.line(b.vendor.address)
    s.line(f"GSTIN: {b.vendor_gstin}")
    bottom = s.y
    s.y = top
    if b.number:
        s.line("Invoice No: ", number_ent(b), x=360)
    if b.issued:
        s.line("Invoice Date: ", b.issued, x=360)
    s.line("Due Date: ", b.due, x=360)
    s.y = min(bottom, s.y) - 14
    s.line("Bill To:", bold=True)
    s.line(b.buyer.ent)
    s.line(b.buyer.address)
    s.line(f"GSTIN: {b.buyer_gstin}")
    s.line("Attention: ", b.contact, gap=14)
    xs = [MARGIN, 72, 300 + 10, 370, 455, PAGE_W - MARGIN]
    table_row(s, ["#", "Description", "HSN", "Qty", "Rate", "Amount"], xs, bold=True)
    for n, (desc, qty, rate, amount) in enumerate(b.items, 1):
        table_row(s, [str(n), desc, str(7300 + n), str(qty), money(rate, "plain"), money(amount, "plain")], xs)
    s.rule()
    totals = [("Subtotal", b.subtotal), ("CGST @ 9%", b.tax / 2), ("SGST @ 9%", b.tax - (b.tax / 2).quantize(Decimal("0.01")))]
    for label, value in totals:
        s.put(360, label)
        s.put(PAGE_W - MARGIN, money(value, "plain"), right=True)
        s.down(15)
    if b.total is not None:
        s.put(360, "Total", bold=True)
        s.put(PAGE_W - MARGIN, money(b.total, "symbol"), bold=True, right=True)
        s.down(18)
    if b.words:
        s.line(f"Amount in words: {b.words}", gap=18)
    s.line("Payment is due within the period shown above. Goods once sold will not be taken back.", size=8, gap=24)
    s.line("Authorised Signatory: ", b.signatory)


def t_compact(s: Sheet, b: Bill):
    s.line("INVOICE", size=16, bold=True, gap=12)
    if b.number:
        s.line("Invoice #: ", number_ent(b))
    if b.issued:
        s.line("Date: ", b.issued)
    s.line("Payment Due: ", b.due, gap=12)
    s.line("From: ", b.vendor.ent)
    s.line(b.vendor.address)
    s.line(f"GSTIN: {b.vendor_gstin}", gap=12)
    s.line("To: ", b.buyer.ent)
    s.line(b.buyer.address, gap=16)
    xs = [MARGIN, 340, 440, PAGE_W - MARGIN]
    table_row(s, ["Item", "Quantity", "Unit Price", "Amount"], xs, bold=True)
    s.rule()
    for desc, qty, rate, amount in b.items:
        table_row(s, [desc, str(qty), money(rate, "plain"), money(amount, "plain")], xs)
    s.rule()
    rows = [("Sub Total", money(b.subtotal, "rs")), ("GST (18%)", money(b.tax, "rs"))]
    if b.total is not None:
        rows.append(("Grand Total", money(b.total, "rs")))
    for label, value in rows:
        s.put(340, label, bold=label == "Grand Total")
        s.put(PAGE_W - MARGIN, value, right=True)
        s.down(15)
    s.down(10)
    if b.words:
        s.line(b.words, size=8, gap=14)
    s.line("Prepared by: ", b.signatory)
    s.line("Customer contact: ", b.contact)


def t_receipt(s: Sheet, b: Bill):
    s.line(b.vendor.ent, size=13, bold=True)
    s.line(b.vendor.address)
    s.line(f"GSTIN: {b.vendor_gstin}", gap=12)
    s.line("PAYMENT RECEIPT", size=12, bold=True, gap=10)
    if b.number:
        s.line("Receipt No: ", number_ent(b))
    if b.issued:
        s.line("Date: ", b.issued, gap=12)
    s.line("Received from: ", b.buyer.ent)
    s.line("Towards: supply of goods and services as per order")
    if b.total is not None:
        s.line("Amount Received: ", money(b.total, "rs"), bold=True)
        s.line(b.words)
    s.line("Mode: bank transfer", gap=20)
    s.line("Received by: ", b.signatory)


def dev_letter(s: Sheet, rng, pool, style: str, defect: str, long: bool):
    a, b = party(rng, pool), party(rng, pool)
    p1, p2 = person(rng, pool), person(rng, pool)
    start = random_day(rng)
    issued = date(start, style)
    later = date(start + dt.timedelta(days=rng.randrange(20, 80)), style)
    if defect == "invalid_date":
        later = impossible_date(rng, style)
    fee, advance = Decimal(rng.randrange(40, 900) * 500), Decimal(rng.randrange(10, 60) * 500)
    s.line(a.ent, size=12, bold=True)
    s.line(a.address, gap=14)
    s.line("Date: ", issued, gap=14)
    s.line("Subject: Engagement for supply and installation work", bold=True, gap=14)
    s.paragraph("This letter confirms that", a.ent, "has engaged", b.ent, "to carry out the work discussed at our meeting. The agreed fee is", money(fee, "symbol"), ", of which an advance of", money(advance, "rs"), "is payable on acceptance.")
    s.paragraph("Ms.", p1, "will coordinate the work on our side and", "Mr.", p2, "will be the point of contact for billing. Please complete the installation no later than", later, ".")
    for _ in range(28 if long else 1):
        s.paragraph("Both parties agree to keep the terms of this engagement confidential and to raise any concern in writing within seven working days of becoming aware of it.")
    s.line("Yours sincerely,", gap=22)
    s.line(p1)
    s.line("For ", a.ent)


# ---------------------------------------------------------------- templates only in test_unseen

def u_bill(s: Sheet, b: Bill):
    s.line(b.vendor.ent, size=13, bold=True)
    s.line(b.vendor.address)
    s.line(f"GST No. {b.vendor_gstin}", gap=14)
    s.line("BILL OF SALE / TAX INVOICE", size=11, bold=True, gap=12)
    if b.number:
        s.line("Bill No.: ", number_ent(b))
    if b.issued:
        s.line("Bill Date: ", b.issued)
    s.line("Pay By: ", b.due, gap=12)
    s.line("Consignee: ", b.buyer.ent)
    s.line(b.buyer.address)
    s.line("Kind Attn: ", b.contact, gap=16)
    xs = [MARGIN, 340, 440, PAGE_W - MARGIN]
    table_row(s, ["Particulars", "Nos", "Price", "Value"], xs, bold=True)
    for desc, qty, rate, amount in b.items:
        table_row(s, [desc, str(qty), money(rate, "plain"), money(amount, "plain")], xs)
    s.rule()
    rows = [("Taxable Value", money(b.subtotal, "inr")), ("IGST @ 18%", money(b.tax, "inr"))]
    if b.total is not None:
        rows.append(("Amount Payable", money(b.total, "inr")))
    for label, value in rows:
        s.put(300, label)
        s.put(PAGE_W - MARGIN, value, right=True)
        s.down(15)
    s.down(10)
    if b.words:
        s.line(f"({b.words.replace('Rupees', 'INR')})", gap=26)
    s.line("For ", b.vendor.ent)
    s.line(b.signatory)
    s.line("Proprietor / Partner", size=8)


def u_memo(s: Sheet, b: Bill):
    s.line("Service Invoice", size=15, bold=True, gap=12)
    s.line(b.vendor.ent, bold=True)
    s.line(b.vendor.address)
    s.line(f"GSTIN {b.vendor_gstin}", gap=16)
    xs = [MARGIN, 230, 400]
    for x, label in zip(xs, ["Reference", "Dated", "Settle before"], strict=True):
        s.put(x, label, bold=True)
    s.down(14)
    if b.number:
        s.put(xs[0], number_ent(b))
    if b.issued:
        s.put(xs[1], b.issued)
    s.put(xs[2], b.due)
    s.down(24)
    s.line("Raised to")
    s.line(b.buyer.ent, gap=16)
    xs2 = [MARGIN, 340, 440, PAGE_W - MARGIN]
    table_row(s, ["Service", "Units", "Cost", "Line Total"], xs2, bold=True)
    for desc, qty, rate, amount in b.items:
        table_row(s, [desc, str(qty), money(rate, "plain"), money(amount, "plain")], xs2)
    s.rule()
    s.put(340, "Net")
    s.put(PAGE_W - MARGIN, money(b.subtotal, "symbol"), right=True)
    s.down(15)
    s.put(340, "Tax 18%")
    s.put(PAGE_W - MARGIN, money(b.tax, "symbol"), right=True)
    s.down(15)
    if b.total is not None:
        s.put(340, "Balance Due", bold=True)
        s.put(PAGE_W - MARGIN, money(b.total, "symbol"), right=True, bold=True)
        s.down(20)
    s.line("Queries: ", b.contact, " (accounts desk)")
    s.line("Approved: ", b.signatory)


def unseen_letter(s: Sheet, rng, pool, style: str, defect: str, long: bool):
    a, b = party(rng, pool), party(rng, pool)
    p1, p2, p3 = person(rng, pool), person(rng, pool), person(rng, pool)
    start = random_day(rng)
    held = date(start, style)
    target = date(start + dt.timedelta(days=rng.randrange(10, 60)), style)
    if defect == "invalid_date":
        target = impossible_date(rng, style)
    budget = Decimal(rng.randrange(20, 400) * 1000)
    s.line("MINUTES OF MEETING", size=13, bold=True, gap=14)
    s.line("Held on: ", held)
    s.line("Present: ", p1, ", ", p2, ", ", p3, gap=16)
    s.paragraph(p1, "reported that the quotation received from", a.ent, "is within the approved budget of", money(budget, "slash"), ".", p2, "asked whether", b.ent, "had been considered as an alternative supplier.")
    s.paragraph("The team decided to issue the order to", a.ent, "and asked", p3, "to confirm delivery by", target, ". A deposit of", money(budget / 4, "symbol_tight"), "will be released after confirmation.")
    for _ in range(26 if long else 1):
        s.paragraph("Open actions will be reviewed at the next meeting and owners are expected to circulate a short written update beforehand.")
    s.line("Recorded by ", p2)


# ---------------------------------------------------------------- templates only in test_fresh

def f_service(s: Sheet, b: Bill):
    s.line(b.vendor.ent, size=16, bold=True, gap=6)
    s.line(b.vendor.address, size=8)
    s.line(f"GSTIN/UIN: {b.vendor_gstin}", size=8, gap=18)
    s.line("Tax Invoice", size=12, bold=True, gap=10)
    if b.number:
        s.line("Invoice Ref: ", number_ent(b))
    if b.issued:
        s.line("Date of Issue: ", b.issued)
    s.line("Payment due by: ", b.due, gap=14)
    s.line("Client: ", b.buyer.ent)
    s.line(b.buyer.address)
    s.line("Contact: ", b.contact, gap=16)
    xs = [MARGIN, 340, 440, PAGE_W - MARGIN]
    table_row(s, ["Item Description", "Qty", "Unit Rate", "Amount (INR)"], xs, bold=True)
    s.rule()
    for desc, qty, rate, amount in b.items:
        table_row(s, [desc, str(qty), money(rate, "plain"), money(amount, "plain")], xs)
    s.rule()
    rows = [("Total before tax", money(b.subtotal, "plain")), ("Add: GST @ 18%", money(b.tax, "plain"))]
    if b.total is not None:
        rows.append(("Net Payable", money(b.total, "symbol")))
    for label, value in rows:
        s.put(320, label, bold=label == "Net Payable")
        s.put(PAGE_W - MARGIN, value, right=True)
        s.down(15)
    s.down(10)
    if b.words:
        s.line(f"Amount chargeable (in words): {b.words}", size=8, gap=26)
    s.line("Issued by: ", b.signatory)
    s.line("This is a computer generated document.", size=7)


def f_cash_memo(s: Sheet, b: Bill):
    s.line("CASH / CREDIT MEMO", size=9, gap=8)
    s.line(b.vendor.ent, size=14, bold=True)
    s.line(b.vendor.address)
    s.line(f"GSTIN : {b.vendor_gstin}", gap=14)
    top = s.y
    if b.number:
        s.line("Memo No. ", number_ent(b))
    bottom = s.y
    s.y = top
    if b.issued:
        s.line("Dt. ", b.issued, x=380)
    s.y = min(bottom, s.y) - 4
    s.line("M/s ", b.buyer.ent)
    s.line("Credit period ends: ", b.due, gap=14)
    xs = [MARGIN, 80, 340, 440, PAGE_W - MARGIN]
    table_row(s, ["Sr", "Goods", "Qty", "Rate", "Amount"], xs, bold=True)
    for n, (desc, qty, rate, amount) in enumerate(b.items, 1):
        table_row(s, [str(n), desc, str(qty), money(rate, "plain"), money(amount, "plain")], xs)
    s.rule()
    half = (b.tax / 2).quantize(Decimal("0.01"))
    rows = [("Sub-total", b.subtotal), ("CGST 9%", half), ("SGST 9%", b.tax - half)]
    for label, value in rows:
        s.put(340, label)
        s.put(PAGE_W - MARGIN, money(value, "plain"), right=True)
        s.down(15)
    if b.total is not None:
        s.put(340, "Payable Amount", bold=True)
        s.put(PAGE_W - MARGIN, money(b.total, "rs"), bold=True, right=True)
        s.down(20)
    if b.words:
        s.line(f"In words : {b.words}", gap=28)
    s.line("Customer signature", size=8, gap=10)
    s.line("Salesperson: ", b.signatory, "   Buyer's representative: ", b.contact)


def work_order(s: Sheet, rng, pool, style: str, defect: str, long: bool):
    a, b = party(rng, pool), party(rng, pool)
    p1, p2 = person(rng, pool), person(rng, pool)
    start = random_day(rng)
    issued = date(start, style)
    finish = date(start + dt.timedelta(days=rng.randrange(15, 90)), style)
    if defect == "invalid_date":
        finish = impossible_date(rng, style)
    value = Decimal(rng.randrange(30, 600) * 1000)
    s.line("WORK ORDER", size=14, bold=True, gap=12)
    s.line("Issued on: ", issued)
    s.line("Issued to: ", b.ent)
    s.line("Issued by: ", a.ent, gap=16)
    s.paragraph("Dear", p2, ",")
    s.paragraph("Further to your proposal,", a.ent, "is pleased to place this order with", b.ent, "for a total value of", money(value, "rs"), ". Work must be completed on or before", finish, ".")
    s.paragraph("A mobilisation amount of", money(value / 5, "symbol"), "will be paid within ten days.", p1, "of our projects team will supervise the site.")
    for _ in range(24 if long else 1):
        s.paragraph("All materials remain subject to inspection and any item that does not meet the agreed specification will be returned at the cost of the supplier.")
    s.line("Regards,", gap=20)
    s.line(p1)


BILL_TEMPLATES = {
    "classic": (t_classic, ["slash", "dash", "mon"]),
    "compact": (t_compact, ["long", "slash", "mon"]),
    "receipt": (t_receipt, ["dash", "long", "slash"]),
    "bill_of_sale": (u_bill, ["iso", "dot", "us_long"]),
    "service_memo": (u_memo, ["ordinal", "short", "iso"]),
    "service_bill": (f_service, ["long", "dot", "slash"]),
    "cash_memo": (f_cash_memo, ["dash", "short", "mon"]),
}
NUMBER_STYLES = {
    "classic": lambda r: f"INV-{r.choice([2025, 2026])}-{r.randrange(1, 9999):04d}",
    "compact": lambda r: f"{r.choice('NQSV')}{r.choice('CXRT')}/{r.choice(['25-26', '26-27'])}/{r.randrange(1, 999):03d}",
    "receipt": lambda r: f"RCPT-{r.randrange(100, 99999):05d}",
    "bill_of_sale": lambda r: f"B-{r.randrange(10000, 99999)}",
    "service_memo": lambda r: f"SM/{r.randrange(1000, 9999)}/{r.choice('ABCD')}",
    "service_bill": lambda r: f"{r.choice(['KV', 'MD', 'QX'])}{r.randrange(2025, 2027)}{r.randrange(100, 999)}",
    "cash_memo": lambda r: f"{r.randrange(1000, 99999)}",
}


PROSE = {
    dev_letter: ("letter", ["long", "slash", "mon"]),
    unseen_letter: ("minutes", ["us_long", "ordinal", "dot"]),
    work_order: ("work_order", ["long", "us_long", "dash"]),
}


def build_split(name: str, seed: int, pool_name: str, bill_templates, letter, counts: dict):
    rng = random.Random(seed)
    pool = POOLS[pool_name]
    out = ROOT / "data" / "synthetic" / name
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    documents: list[dict] = []
    originals: list[tuple[str, Bill, str]] = []
    defect_index = receipt_index = 0

    def finish(sheet: Sheet, filename: str, template: str, flags, fields):
        sheet.save()
        documents.append({"file": filename, "template": template, "flags": sorted(flags),
                          "fields": fields, "entities": sheet.entities})

    for template in bill_templates:
        render, styles = BILL_TEMPLATES[template]
        for i in range(counts["per_bill_template"]):
            if template == "receipt":
                defect = RECEIPT_DEFECTS[receipt_index % len(RECEIPT_DEFECTS)]
                receipt_index += 1
            else:
                defect = DEFECTS[defect_index % len(DEFECTS)]
                defect_index += 1
            many = template == "classic" and i == 0
            bill = make_bill(rng, pool, NUMBER_STYLES[template](rng), rng.choice(styles), defect, many)
            if template == "receipt":
                bill.due = None
            filename = f"{template}_{i:03d}.pdf"
            sheet = Sheet(out / filename)
            render(sheet, bill)
            total = None
            if bill.total is not None:
                total = money_value(bill.total)
            fields = {
                "invoice_number": bill.number,
                "invoice_date": bill.issued.value if bill.issued else None,
                "total": total,
                "vendor": bill.vendor.name,
            }
            # the service memo prints no amount in words, so that defect cannot show on it
            invisible = template == "service_memo" and defect == "words_mismatch"
            flags = [] if defect == "none" or invisible else [FLAG_FOR.get(defect, defect)]
            finish(sheet, filename, template, flags, fields)
            if defect == "none":
                originals.append((template, bill, filename))

    # Duplicates: the same bill submitted a second time.
    chosen = rng.sample(originals, counts["duplicates"])
    for n, (template, bill, source) in enumerate(chosen):
        filename = f"resubmitted_{n:03d}.pdf"
        sheet = Sheet(out / filename)
        BILL_TEMPLATES[template][0](sheet, bill)
        original = next(d for d in documents if d["file"] == source)
        original["flags"] = ["duplicate"]
        finish(sheet, filename, template, ["duplicate"], dict(original["fields"]))

    for i in range(counts["letters"]):
        defect = "invalid_date" if i % 5 == 2 else "none"
        filename = f"letter_{i:03d}.pdf"
        sheet = Sheet(out / filename)
        kind, styles = PROSE[letter]
        style = rng.choice(styles)
        letter(sheet, rng, pool, style, defect, long=i == 0)
        flags = [] if defect == "none" else [defect]
        finish(sheet, filename, kind, flags, {})

    labels = {"synthetic": True, "note": "Generated by scripts/generate_dataset.py. No real documents or people.",
              "as_of": AS_OF.isoformat(), "seed": seed, "documents": documents}
    (out / "labels.json").write_text(json.dumps(labels, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"{name}: {len(documents)} documents, {sum(len(d['entities']) for d in documents)} entities")


def main():
    seen = ["classic", "compact", "receipt"]
    build_split("dev", 11, "dev", seen, dev_letter, {"per_bill_template": 20, "duplicates": 3, "letters": 10})
    build_split("test_seen", 2027, "test", seen, dev_letter, {"per_bill_template": 30, "duplicates": 5, "letters": 15})
    build_split("dev_b", 4099, "test", ["bill_of_sale", "service_memo"], unseen_letter,
                {"per_bill_template": 40, "duplicates": 5, "letters": 15})
    build_split("test_fresh", 7781, "fresh", ["service_bill", "cash_memo"], work_order,
                {"per_bill_template": 40, "duplicates": 5, "letters": 15})


if __name__ == "__main__":
    main()
