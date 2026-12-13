"""Необязательные поля v3.0 в двухстраничном PDF-паспорте."""

import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np

from neurowings.core import pdf_passport
from neurowings.core.calculations import identify_breed
from neurowings.core.colony_analysis import analyze_colony
from neurowings.core.data_models import ImageData, Wing, WingAnalysis
from neurowings.core.passport_verify import (
    build_passport_payload, create_passport_qr_bundle, decode_passport_token,
)


class PassportV300PdfTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.image = ImageData(self.root / "Улей.jpg")
        for index in range(25):
            ci = 2.50 + 0.02 * (index % 5)
            dsa = 2.0 + 0.2 * (index % 4)
            hi = 0.98 + 0.01 * (index % 3)
            breeds, valid = identify_breed(ci, dsa, hi)
            self.image.wings.append(Wing(analysis=WingAnalysis(
                CI=ci, DsA=dsa, HI=hi, breeds=breeds, index_valid=valid,
                is_valid=True, is_identified=bool(breeds), kausche_angle=151.0,
            )))

    @staticmethod
    def extensions():
        return {
            "caste": "drone",
            "scutum_width_mm": 4.58,
            "drone_summary": {
                "verdict_title": "Трутни соответствуют ориентиру",
                "below_class_11_count": 2,
                "hamuli_mean": 21.4,
            },
            "multivariate_summary": {
                "best_breed_ru": "Карника",
                "top_posterior_pct": 87.5,
            },
        }

    def unfit_drone_sample(self):
        image = ImageData(self.root / "Отцовская семья.aek", caste="drone")
        breeds, valid = identify_breed(1.50, -5, .8)
        image.wings = [Wing(analysis=WingAnalysis(CI=1.50, DsA=-5, HI=.8,
                            breeds=breeds, index_valid=valid, is_valid=True, is_identified=True))
                       for _ in range(24)]
        return image, analyze_colony(image, target_breed="Mellifera")

    def test_drone_passport_and_apiary_book_use_drone_verdict(self):
        import fitz

        image, result = self.unfit_drone_sample()
        drone = result.drone_result
        self.assertEqual((drone.valid_count, drone.verdict_status), (24, "unfit"))
        target = self.root / "Семья.pdf"
        pdf_passport.generate_pdf_passport(image, target, analysis_result=result)
        with fitz.open(target) as pdf:
            pages = [" ".join(page.get_text().split()) for page in pdf]
        self.assertIn(f"Заключение: {drone.verdict_title}", pages[0])
        self.assertIn(drone.recommendations[0], pages[0])
        for page in pages:
            self.assertIn(drone.verdict_title, page)
            self.assertNotIn("Элита", page)
            self.assertNotIn("18 из 18", page)

        book = self.root / "Сборник.pdf"
        pdf_passport.generate_apiary_pdf_book([{"data": image}], book, target_breed="Mellifera")
        with fitz.open(book) as pdf:
            self.assertIn("Выбраковка", pdf[0].get_text())
            self.assertNotIn("Элита", pdf[0].get_text())
        image.wings = image.wings[:3]
        small = analyze_colony(image, target_breed="Mellifera")
        self.assertEqual(pdf_passport._category(small), "Мало крыльев")

    @patch.dict("os.environ", {"NEUROWINGS_PASSPORT_SIGNING_KEY": ""})
    def test_unfit_drone_qr_in_passport_and_apiary_book(self):
        import fitz
        try:
            from app.modules.passports import parse_and_verify_token
        except ModuleNotFoundError as exc:
            if exc.name not in ("app", "app.modules", "app.modules.passports"):
                raise
            self.skipTest("Для проверки токена добавьте каталог сайта seo-api в PYTHONPATH")

        image, result = self.unfit_drone_sample()
        single = self.root / "Семья.pdf"
        book = self.root / "Сборник.pdf"
        pdf_passport.generate_pdf_passport(image, single, analysis_result=result)
        pdf_passport.generate_apiary_pdf_book([{"data": image}], book, target_breed="Mellifera")
        for path, index in ((single, 0), (book, 1)):
            with self.subTest(path=path.name), fitz.open(path) as pdf:
                page = pdf[index]
                qr, = page.get_images()
                rect, = page.get_image_rects(qr)
                pix = page.get_pixmap(dpi=450, colorspace=fitz.csGRAY, clip=rect + (-4, -4, 4, 4))
                pixels = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
                url, _, _ = cv2.QRCodeDetector().detectAndDecode(pixels)
                self.assertTrue(url.startswith("https://pchelovodam.ru/verify?t="))
                token, = parse_qs(urlsplit(url).query)["t"]
                payload = decode_passport_token(token)
                self.assertEqual((payload["sc"], payload["mx"]), (0, 0))
                self.assertEqual(payload["cat"], "Трутни: Не пригодна для случного пункта")
                verified = parse_and_verify_token(token)
                self.assertEqual(verified["status"], "valid")
                self.assertEqual(verified["payload"], payload)

    @patch.dict("os.environ", {"NEUROWINGS_PASSPORT_SIGNING_KEY": ""})
    def test_drone_qr_readable_at_different_view_scales(self):
        import fitz

        image, result = self.unfit_drone_sample()
        target = self.root / "Проверка масштаба.pdf"
        pdf_passport.generate_pdf_passport(image, target, analysis_result=result)
        with fitz.open(target) as doc:
            page = doc[0]
            qr, = page.get_images()
            rect, = page.get_image_rects(qr)
            for dpi in (400, 450, 500):
                with self.subTest(dpi=dpi):
                    pix = page.get_pixmap(dpi=dpi, colorspace=fitz.csGRAY, clip=rect + (-4, -4, 4, 4))
                    pixels = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
                    url, _, _ = cv2.QRCodeDetector().detectAndDecode(pixels)
                    self.assertTrue(url.startswith("https://pchelovodam.ru/verify?t="))
                    token, = parse_qs(urlsplit(url).query)["t"]
                    self.assertEqual(decode_passport_token(token)["fam"], image.path.stem)

    def test_drone_qr_fallback_and_explicit_verdict(self):
        image, result = self.unfit_drone_sample()
        payload = build_passport_payload(result, image.path.stem)
        self.assertEqual((payload["sc"], payload["mx"], payload["cat"]),
                         (0, 0, "Трутни: Не пригодна для случного пункта"))

        worker_result = analyze_colony(self.image, reanalyze_wings=False)
        payload = create_passport_qr_bundle(worker_result, "Улей", drone_verdict="Нужен контроль")["payload"]
        self.assertEqual((payload["sc"], payload["mx"], payload["cat"]), (0, 0, "Трутни: Нужен контроль"))
        payload = build_passport_payload(worker_result, "Улей", caste="drone")
        self.assertEqual((payload["sc"], payload["mx"], payload["cat"]), (0, 0, "Трутни: Нет данных"))

    @patch.dict("os.environ", {"NEUROWINGS_PASSPORT_SIGNING_KEY": ""})
    def test_worker_passport_qr_readback_with_difficult_mask(self):
        import fitz

        target = self.root / "Сложный QR.pdf"
        # При такой дате стандартный рисунок v2.8.5 не распознавался даже без печати.
        with patch.object(pdf_passport, "datetime") as clock:
            clock.now.return_value = datetime(2026, 12, 14, 0, 10)
            pdf_passport.generate_pdf_passport(
                self.image, target, analysis_result=analyze_colony(self.image, reanalyze_wings=False),
                **self.extensions(),
            )
        with fitz.open(target) as doc:
            page = doc[0]
            rect, = page.get_image_rects(page.get_images()[0])
            for dpi in (400, 450, 500):
                with self.subTest(dpi=dpi):
                    clip = None if dpi == 450 else rect + (-4, -4, 4, 4)
                    pix = page.get_pixmap(dpi=dpi, colorspace=fitz.csGRAY, clip=clip)
                    pixels = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
                    url, _, _ = cv2.QRCodeDetector().detectAndDecode(pixels)
                    self.assertTrue(url.startswith("https://pchelovodam.ru/verify?t="))
                    token, = parse_qs(urlsplit(url).query)["t"]
                    payload = decode_passport_token(token)
                    self.assertEqual((payload["dt"], payload["fam"]), ("2026-12-14", self.image.path.stem))

    def test_optional_fields_keep_two_pages_and_decodable_qr(self):
        try:
            import fitz
        except ImportError:
            self.skipTest("Для подсчёта страниц и рендера PDF нужен PyMuPDF")

        target = self.root / "Паспорт.pdf"
        pdf_passport.generate_pdf_passport(
            self.image, target, analysis_result=analyze_colony(self.image, reanalyze_wings=False),
            **self.extensions(),
        )
        self.assertTrue(target.read_bytes().startswith(b"%PDF-"))
        self.assertGreater(target.stat().st_size, 5 * 1024)
        with fitz.open(target) as doc:
            self.assertEqual(len(doc), 2)
            self.assertIn("Трутни", doc[0].get_text())
            self.assertIn("Скутум матки: 4.58 мм", doc[0].get_text())
            page2_text = doc[1].get_text()
            self.assertIn("Трутни соответствуют ориентиру", page2_text)
            self.assertIn("Ниже класса 11: 2", page2_text)
            self.assertIn("Зацепки: 21.40", page2_text)
            self.assertIn("Карника", page2_text)
            self.assertIn("87.5%", page2_text)
            pix = doc[0].get_pixmap(dpi=450, colorspace=fitz.csGRAY)
            pixels = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
        decoded, _, _ = cv2.QRCodeDetector().detectAndDecode(pixels)
        self.assertTrue(decoded.startswith("https://pchelovodam.ru/verify?t="))

    def test_apiary_book_passes_optional_fields_into_family_passport(self):
        target = self.root / "Сборник.pdf"
        entry = {"data": self.image, "name": "Улей v3", **self.extensions()}
        pdf_passport.generate_apiary_pdf_book([entry], target)
        try:
            import fitz
        except ImportError:
            self.skipTest("Для проверки PDF-сборника нужен PyMuPDF")
        with fitz.open(target) as doc:
            self.assertEqual(len(doc), 3)
            self.assertIn("Трутни", doc[1].get_text())
            self.assertIn("Скутум матки: 4.58 мм", doc[1].get_text())
            self.assertIn("Трутни соответствуют ориентиру", doc[2].get_text())
            self.assertIn("Карника", doc[2].get_text())

    def test_source_files_use_only_short_dash(self):
        root = Path(__file__).resolve().parents[1]
        for relative in ("neurowings/core/pdf_passport.py", "tests/test_v300_pdf_extensions.py"):
            source = (root / relative).read_text(encoding="utf-8")
            self.assertNotIn(chr(0x2014), source, relative)
            self.assertNotIn(chr(0x2013), source, relative)


if __name__ == "__main__":
    unittest.main()
