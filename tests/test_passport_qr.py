"""Проверки токена v1 и QR-кода на первой странице PDF-паспорта."""

import base64
import hashlib
import hmac
import re
import tempfile
import unittest
from copy import deepcopy
from datetime import datetime
from itertools import combinations, product
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_pdf import PdfPages

from neurowings.core import pdf_passport
from neurowings.core.calculations import identify_breed
from neurowings.core.colony_analysis import ColonyAnalysisResult, IndexStats, analyze_colony
from neurowings.core.constants import APP_VERSION
from neurowings.core.data_models import ImageData, Wing, WingAnalysis, WingPoint
from neurowings.core.passport_verify import (
    build_passport_payload,
    build_passport_verify_url,
    create_passport_qr_bundle,
    decode_and_verify_passport_token,
    encode_passport_token,
    make_qr_matrix,
)


class PassportTokenTests(unittest.TestCase):
    def setUp(self):
        self.result = ColonyAnalysisResult(
            total=25, eval_breed="Carnica", total_score=16,
            ci=IndexStats(mean=2.54327, std=0.0332),
            dsa=IndexStats(mean=-2.141, std=0.4401),
            hi=IndexStats(mean=0.87352, std=0.0211),
        )

    def test_v1_canonical_bytes_and_stable_id(self):
        bundle = create_passport_qr_bundle(
            self.result, "Улей 7", "2026-12-11", signing_key="",
        )
        payload = bundle["payload"]
        without_id = (
            '{"br":"Carnica","ci":[2.543,0.033],"dsa":[-2.14,0.44],'
            '"dt":"2026-12-11","fam":"Улей 7","hi":[0.874,0.021],'
            f'"mx":18,"n":25,"sc":16,"v":1,"ver":"{APP_VERSION}"}}'
        )
        suffix = hashlib.sha256(without_id.encode("utf-8")).hexdigest()[:8].upper()
        passport_id = f"NW-20261211-{suffix}"
        self.assertEqual(bundle["passport_id"], passport_id)
        self.assertEqual(payload["id"], passport_id)
        self.assertEqual(build_passport_payload(self.result, "Улей 7", "2026-12-11"), payload)
        self.assertNotEqual(build_passport_payload(self.result, "Улей 7", "2026-12-12")["id"], passport_id)

        canonical = without_id.replace('"mx"', f'"id":"{passport_id}","mx"').encode("utf-8")
        encoded = base64.urlsafe_b64encode(canonical).decode("ascii").rstrip("=")
        checksum = hashlib.sha256(canonical).hexdigest()[:12]
        self.assertEqual(bundle["token"], f"{encoded}.{checksum}")
        self.assertEqual(decode_and_verify_passport_token(bundle["token"]), payload)
        self.assertEqual(bundle["url"], f"https://pchelovodam.ru/verify?t={bundle['token']}")
        self.assertEqual(build_passport_verify_url(bundle["token"], "https://pchelovodam.ru/verify/"), bundle["url"])

    def test_optional_fields_and_length_limits(self):
        self.result.eval_breed = None
        self.result.breed_score_mode = "threshold_90"
        bundle = create_passport_qr_bundle(
            self.result, "Семья " + chr(0x2014) + " " + "Ш" * 64, "2026-12-11",
            queen_number="М" * 30, tergite_color="2-3R - яркие жёлтые кольца",
            p4_style="kartashov_axes", mating_mode="free_mated", apiary="П" * 40,
            signing_key="",
        )
        payload = decode_and_verify_passport_token(bundle["token"])
        self.assertEqual(payload["fam"], "Семья - " + "Ш" * 56)
        self.assertEqual(payload["br"], "Hybrid")
        self.assertEqual(payload["qn"], "М" * 24)
        self.assertEqual(payload["tg"], "2-3R")
        self.assertEqual(payload["p4"], "kartashov_axes")
        self.assertEqual(payload["mm"], "free")
        self.assertEqual(payload["sm"], "t90")
        self.assertEqual(payload["ap"], "П" * 32)
        self.assertLess(len(bundle["url"]), 900)

    def test_checksum_and_hmac(self):
        payload = build_passport_payload(self.result, "Семья 7", "2026-12-11")
        unsigned = encode_passport_token(payload)
        replacement = "1" if unsigned[-1] == "0" else "0"
        with self.assertRaises(ValueError):
            decode_and_verify_passport_token(unsigned[:-1] + replacement)

        signing_key = "synthetic-test-key"
        with patch.dict("os.environ", {"NEUROWINGS_PASSPORT_SIGNING_KEY": signing_key}):
            signed = create_passport_qr_bundle(self.result, "Семья 7", "2026-12-11")["token"]
        encoded = unsigned.split(".")[0]
        canonical = base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4))
        signature = hmac.new(signing_key.encode("utf-8"), canonical, hashlib.sha256).hexdigest()[:24]
        self.assertEqual(signed, f"{unsigned}.{signature}")
        self.assertEqual(decode_and_verify_passport_token(signed, signing_key), payload)
        with self.assertRaises(ValueError):
            decode_and_verify_passport_token(signed, "different-test-key")
        with self.assertRaises(ValueError):
            decode_and_verify_passport_token(unsigned, signing_key)
        with self.assertRaises(ValueError):
            decode_and_verify_passport_token(signed)

    def test_optional_qrcode_import(self):
        with patch.dict("sys.modules", {"qrcode": None}):
            self.assertIsNone(make_qr_matrix("https://pchelovodam.ru/verify"))


class PassportPdfTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.directory = Path(directory)
        self.now = datetime(2026, 12, 11, 9, 7)
        clock = self.enterContext(patch.object(pdf_passport, "datetime", wraps=datetime))
        clock.now.return_value = self.now
        self.enterContext(patch.dict("os.environ", {"NEUROWINGS_PASSPORT_SIGNING_KEY": ""}))
        self.sample = ImageData(self.directory / "Улей 7.jpg")
        self.sample.apiary = "Лесная поляна"
        for index in range(25):
            ci, dsa, hi = 2.50 + 0.02 * (index % 5), 2.0 + 0.2 * (index % 4), 0.98 + 0.01 * (index % 3)
            breeds, valid = identify_breed(ci, dsa, hi)
            self.sample.wings.append(Wing(analysis=WingAnalysis(
                CI=ci, DsA=dsa, HI=hi, breeds=breeds, index_valid=valid, is_valid=True,
                is_identified=bool(breeds), kausche_angle=151.0,
            )))

    def test_real_passport_qr_and_header_layout(self):
        result = analyze_colony(
            self.sample, target_breed="Carnica", reanalyze_wings=False,
            breed_score_mode="threshold_90", mating_mode="free_mated",
        )
        path = self.directory / "Паспорт.pdf"
        family_name = "Семья " + "Ш" * 64
        queen = "М" * 30
        tergite = "2-3R - яркие жёлтые кольца"
        with patch.object(PdfPages, "savefig", autospec=True, side_effect=PdfPages.savefig) as save:
            saved = pdf_passport.generate_pdf_passport(
                self.sample, path, family_name, analysis_result=result,
                subtitle="Объединено 3 файла с длинными именами сканов крыльев",
                queen_number=queen, tergite_color=tergite, comb_age="dark", p4_style="kartashov_axes",
            )
        self.assertEqual(saved, path)
        self.assertTrue(path.is_file())
        self.assertGreater(path.stat().st_size, 10 * 1024)
        self.assertEqual(save.call_count, 2)
        expected = create_passport_qr_bundle(
            result, family_name, self.now.date(), queen_number=queen, tergite_color=tergite,
            p4_style="kartashov_axes", mating_mode="free_mated", apiary=self.sample.apiary,
        )

        figure = save.call_args_list[0].args[1]
        header, qr_axes, table = figure.axes[:3]
        figure.set_dpi(400)
        canvas = FigureCanvasAgg(figure)
        canvas.draw()
        renderer = canvas.get_renderer()
        qr = qr_axes.bbox
        header_bounds = header.patches[0].get_window_extent(renderer)
        self.assertAlmostEqual(qr.width, qr.height)
        self.assertGreater(qr.x0, header_bounds.x0)
        self.assertLess(qr.x1, header_bounds.x1)
        self.assertGreater(qr.y0, header_bounds.y0)
        self.assertLess(qr.y1, header_bounds.y1)
        self.assertGreater(qr.y0, table.bbox.y1)
        text_bounds = [
            (artist.get_bbox_patch() or artist).get_window_extent(renderer) for artist in header.texts
        ]
        for bounds in text_bounds:
            self.assertLessEqual(bounds.x1, header.transAxes.transform((0.835, 0))[0])
            self.assertGreaterEqual(bounds.y0, header_bounds.y0)
        for first, second in combinations(text_bounds, 2):
            self.assertFalse(first.overlaps(second), f"{first.bounds} overlaps {second.bounds}")
        caption = next(text for text in figure.texts if text.get_text().startswith("Проверка QR"))
        self.assertIn(expected["passport_id"], caption.get_text())
        self.assertGreater(caption.get_window_extent(renderer).y0, header_bounds.y0)
        self.assertTrue(any(
            text.get_text() == f"ID: {expected['passport_id']} | pchelovodam.ru/verify"
            for text in figure.texts
        ))

        # При наличии PyMuPDF проверяем пиксели готового файла. Иначе берём ту же страницу из Agg.
        try:
            import fitz
        except ImportError:
            rgba = np.asarray(canvas.buffer_rgba())
            height = rgba.shape[0]
            crop = rgba[height - round(qr.y1):height - round(qr.y0), round(qr.x0):round(qr.x1)]
            pixels = cv2.cvtColor(crop, cv2.COLOR_RGBA2GRAY)
        else:
            with fitz.open(path) as document:
                self.assertEqual(len(document), 2)
                page = document[0]
                self.assertIn(expected["passport_id"], page.get_text())
                self.assertIn("pchelovodam.ru/verify", page.get_text())
                self.assertNotIn(expected["passport_id"], document[1].get_text())
                # В готовом PDF всё заключение должно поместиться внутри рамки с отступом.
                words = page.get_text("words")
                start = next(i for i, word in enumerate(words) if word[4] == "Заключение:")
                expected_words = f"Заключение: {result.verdict_title}. {result.verdict_recommendation}".split()
                conclusion = words[start:start + len(expected_words)]
                self.assertEqual([word[4] for word in conclusion], expected_words)
                frame_bottom = page.rect.height - header_bounds.y0 * 72 / figure.dpi
                self.assertLessEqual(max(word[3] for word in conclusion), frame_bottom - 2)
                table_heading, = page.search_for(table.get_title(loc="left"))
                self.assertLess(frame_bottom + 2, table_heading.y0)
                position = qr_axes.get_position()
                clip = fitz.Rect(
                    position.x0 * page.rect.width, (1 - position.y1) * page.rect.height,
                    position.x1 * page.rect.width, (1 - position.y0) * page.rect.height,
                )
                pixmap = page.get_pixmap(dpi=400, clip=clip, colorspace=fitz.csGRAY)
                pixels = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(pixmap.height, pixmap.width)
        decoded, _, _ = cv2.QRCodeDetector().detectAndDecode(pixels)
        self.assertEqual(decoded, expected["url"])

    def test_raw_wings_use_requested_p4_style_in_pdf_and_qr(self):
        points = [
            (100, 200), (740, 200), (420, 230), (260, 235),
            (425, 340), (510, 380), (565, 375), (410, 500),
        ]
        auto = Wing(
            points=[WingPoint(x, y, is_manual=False) for x, y in points],
            points_stage2=[WingPoint(x, y, is_manual=False) for x, y in points],
        )
        measured = deepcopy(auto)
        measured.analyze()
        manual = Wing(points=[WingPoint(x, y, is_manual=True) for x, y in points])
        manual.analyze()
        wings = [auto, measured, manual]
        original = deepcopy(wings)
        style = "cbeewing_inner"
        reference = ImageData(self.sample.path, wings=deepcopy(wings))
        balanced = analyze_colony(reference)
        self.assertEqual(reference.apply_p4_style_all_wings(style), 2)
        expected = analyze_colony(reference, reanalyze_wings=False)
        self.assertNotAlmostEqual(expected.hi.mean, balanced.hi.mean, places=3)

        for book in (False, True):
            with self.subTest(book=book):
                path = self.directory / "Паспорт.pdf"
                with (
                    patch.object(PdfPages, "savefig", autospec=True, side_effect=PdfPages.savefig) as save,
                    patch.object(pdf_passport, "make_qr_matrix", wraps=make_qr_matrix) as make_qr,
                ):
                    if book:
                        pdf_passport.generate_apiary_pdf_book([{"data": wings}], path, p4_style=style)
                    else:
                        pdf_passport.generate_pdf_passport(wings, path, p4_style=style)

                make_qr.assert_called_once()
                token = make_qr.call_args.args[0].split("?t=", 1)[1]
                payload = decode_and_verify_passport_token(token)
                self.assertEqual(payload["p4"], style)
                self.assertEqual(payload["hi"], [round(expected.hi.mean, 3), round(expected.hi.std, 3)])

                figure = save.call_args_list[1 if book else 0].args[1]
                table = next(ax.tables[0] for ax in figure.axes if ax.tables)
                self.assertEqual(
                    table[3, 1].get_text().get_text(), f"{expected.hi.mean:.3f} ± {expected.hi.sem:.3f}",
                )
                histogram = next(ax for ax in figure.axes if ax.get_title() == "Распределение HI")
                self.assertAlmostEqual(histogram.lines[0].get_xdata()[0], expected.hi.mean)
                self.assertEqual(wings, original)

    def test_long_title_clears_date_without_qr(self):
        result = analyze_colony(self.sample, reanalyze_wings=False)
        with patch.object(PdfPages, "savefig", autospec=True, side_effect=PdfPages.savefig) as save:
            pdf_passport.generate_pdf_passport(
                self.sample, self.directory / "Паспорт.pdf", "Семья " + "Ш" * 64,
                analysis_result=result, include_qr=False,
            )
        figure = save.call_args_list[0].args[1]
        canvas = FigureCanvasAgg(figure)
        canvas.draw()
        renderer = canvas.get_renderer()
        title, date = figure.axes[0].texts[:2]
        self.assertLess(title.get_window_extent(renderer).x1, date.get_window_extent(renderer).x0)

    def test_histogram_labels_clear_the_footer_in_all_layouts(self):
        for include_qr, has_notes in product((False, True), repeat=2):
            with self.subTest(include_qr=include_qr, has_notes=has_notes):
                result = analyze_colony(
                    self.sample, target_breed="Carnica", reanalyze_wings=False,
                    breed_score_mode="threshold_90" if has_notes else "excel_strict",
                )
                with patch.object(PdfPages, "savefig", autospec=True, side_effect=PdfPages.savefig) as save:
                    pdf_passport.generate_pdf_passport(
                        self.sample, self.directory / "Паспорт.pdf", analysis_result=result,
                        include_qr=include_qr, p4_style="kartashov_axes" if has_notes else "balanced",
                    )
                figure = save.call_args_list[0].args[1]
                canvas = FigureCanvasAgg(figure)
                canvas.draw()
                renderer = canvas.get_renderer()

                labels = [ax.xaxis.label for ax in figure.axes if ax.get_title().startswith("Распределение")]
                self.assertEqual([label.get_text() for label in labels], ["CI", "Градусы", "HI"])
                footer = [text for text in figure.texts if not text.get_text().startswith("Проверка QR")]
                self.assertEqual(len(footer), 2 + include_qr + has_notes)
                self.assertEqual(any(text.get_text().startswith("ID: ") for text in footer), include_qr)
                settings = [text.get_text() for text in footer if text.get_text().startswith("Особые настройки")]
                if has_notes:
                    self.assertEqual(len(settings), 1)
                    self.assertIn("Порог п.6:", settings[0])
                    self.assertIn("Точка 4:", settings[0])
                else:
                    self.assertEqual(settings, [])

                footer_bounds = [text.get_window_extent(renderer) for text in footer]
                for label, bounds in product(labels, footer_bounds):
                    label_bounds = label.get_window_extent(renderer)
                    self.assertFalse(label_bounds.overlaps(bounds), label.get_text())
                    self.assertGreater(label_bounds.y0 - bounds.y1, renderer.points_to_pixels(3))
                for first, second in combinations(footer_bounds, 2):
                    self.assertFalse(first.overlaps(second))

    def test_exports_protect_existing_non_pdf_files(self):
        result = analyze_colony(self.sample, reanalyze_wings=False)
        entries = [{"data": self.sample, "result": result}]
        for suffix, original in product((".tps", ".aek", ".xlsx", ""), (b"existing user data\n", b"")):
            with self.subTest(suffix=suffix, empty=not original):
                path = self.directory / f"Исходный файл{suffix}"
                path.write_bytes(original)
                with self.assertRaises(FileExistsError):
                    pdf_passport.generate_pdf_passport(self.sample, path, analysis_result=result)
                self.assertEqual(path.read_bytes(), original)
                with self.assertRaises(FileExistsError):
                    pdf_passport.generate_apiary_pdf_book(entries, path)
                self.assertEqual(path.read_bytes(), original)

    def test_apiary_book_and_disabled_qr(self):
        result = analyze_colony(self.sample, reanalyze_wings=False)
        book = pdf_passport.generate_apiary_pdf_book(
            [{"data": self.sample, "result": result}], self.directory / "Книга.pdf",
        )
        self.assertEqual(len(re.findall(rb"/Type\s*/Page\b", book.read_bytes())), 3)

        with tempfile.NamedTemporaryFile(dir=self.directory, suffix=".pdf", delete=False) as temporary:
            path = Path(temporary.name)
        self.assertEqual(path.stat().st_size, 0)
        with patch.object(pdf_passport, "create_passport_qr_bundle") as bundle:
            pdf_passport.generate_pdf_passport(path, self.sample, analysis_result=result, include_qr=False)
        bundle.assert_not_called()
        self.assertEqual(len(re.findall(rb"/Type\s*/Page\b", path.read_bytes())), 2)


if __name__ == "__main__":
    unittest.main()
