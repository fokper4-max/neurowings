import os,sys,unittest,tempfile
from pathlib import Path
os.environ['QT_QPA_PLATFORM']='offscreen';sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from PyQt5.QtWidgets import QApplication
app=QApplication([])
from neurowings.core.data_models import *
from neurowings.core.tps_io import *
from neurowings.core.calculations import *
from neurowings.core.image_io import image_size
from neurowings.core.update_manager import *
from neurowings.ui.analysis_widget import AnalysisWidget
class Regression(unittest.TestCase):
 def test_atomic_unicode_precision_empty(self):
  with tempfile.TemporaryDirectory() as t:
   p=Path(t)/'data.tps';d=ImageData(Path('bee_🐝.jpg'),wings=[Wing(points=[WingPoint(i+.25,i+.75) for i in range(8)])],height=100,width=100)
   save_tps_from_image(d,p);load_tps_into_image(d,p);self.assertEqual(d.wings[0].points[0].x,0.0)
   d=ImageData(Path('bee_🐝.jpg'),wings=[Wing(points=[WingPoint(i+.25,i+.75) for i in range(8)])],height=100,width=100)
   save_tps_from_image(d,p,integer_pixels=False);load_tps_into_image(d,p);self.assertEqual(d.wings[0].points[0].x,.25)
   d.wings=[];save_tps_from_image(d,p);load_tps_into_image(d,p);self.assertEqual(d.wings,[])
 def test_bad_block(self):
  with tempfile.TemporaryDirectory() as t:
   p=Path(t)/'bad.tps';p.write_text('LM=8\nbad row\n');d=ImageData(Path('a.jpg'),width=100,height=100)
   with self.assertRaises(ValueError):load_tps_into_image(d,p)
 def test_stats(self):
  self.assertEqual(calculate_hybridization_score([10,10],'Mellifera','CI'),0)
  self.assertEqual(calculate_hybridization_score([0,0],'Mellifera','DsA'),3)
  self.assertEqual(calculate_breed_probability([1.5]*2,[-4]*2,[.8]*2,'Mellifera'),1)
 def test_aggregate(self):
  w=Wing(points=[WingPoint(x,y) for x,y in [(1161,2838),(1810,2789),(1430,2787),(1244,2791),(1422,2668),(1506,2623),(1556,2628),(1404,2497)]]);w.analyze();a=AnalysisWidget();a.update_statistics([w]);self.assertEqual(a.results_table.rowCount(),1)
 def test_updater(self):
  self.assertFalse(is_direct_download_url('http://example.com/a.exe'));self.assertFalse(is_newer_version('2.0.4rc1','2.0.4'))
 def test_exif(self):
  
  from PIL import Image
  with tempfile.TemporaryDirectory() as temp:
   p=Path(temp)/'rotated.jpg';image=Image.new('RGB',(64,32));exif=Image.Exif();exif[274]=8;image.save(p,exif=exif);self.assertEqual(image_size(p),(32,64))
 def test_lossless_project(self):
  from neurowings.core.project_io import save_project,load_project
  with tempfile.TemporaryDirectory() as t:
   path=Path(t)/'a.tps';wing=Wing(points=[WingPoint(i+.25,i+.75,True) for i in range(8)],point_sources=['manual']*8)
   data=ImageData(Path('a.jpg'),wings=[wing],width=100,height=100)
   save_tps_from_image(data,path);save_project(data,path)
   restored=ImageData(Path('a.jpg'));self.assertTrue(load_project(restored,path));self.assertTrue(restored.wings[0].points[0].is_manual)
   path.write_text('LM=0');self.assertFalse(load_project(restored,path))
 def test_crop_center(self):
  import numpy as np
  from neurowings.workers.processing import ProcessingWorker
  worker=ProcessingWorker([],None,None,None,'cpu')
  patch,center=worker._extract_patch(np.zeros((80,80,3),dtype=np.uint8),5,5,256,80,80)
  self.assertEqual(center,(5,5));self.assertEqual(patch.shape,(256,256,3))
 def test_bbox(self):
  from neurowings.ui.graphics_items import BBoxItem
  from PyQt5.QtCore import QPointF
  from types import SimpleNamespace
  b=BBoxItem(0,0,100,100);b._resizing=True;b._resize_handle='r';b._resize_start_rect=b.rect();b._resize_start_pos=QPointF()
  for x in [10,20]:b.mouseMoveEvent(SimpleNamespace(scenePos=lambda:QPointF(x,0),accept=lambda:None))
  self.assertEqual(b.rect().width(),120)
 def test_async_interpretation_stub(self):
  from types import SimpleNamespace as NS
  from neurowings.ui.interpretation_widget import InterpretationWidget
  import time
  class Fake:
   def with_options(self,**kw):return self
   @property
   def chat(self):return NS(completions=NS(create=lambda **kw:NS(choices=[NS(message=NS(content='<stub>'))])))
  widget=InterpretationWidget();widget.set_llm(Fake(),'stub',True);widget._last_payload={'wings':36};widget.request_llm()
  deadline=time.monotonic()+5
  while widget._request.isRunning() and time.monotonic()<deadline:app.processEvents();time.sleep(.01)
  app.processEvents();self.assertIn('<stub>',widget.text_edit.toPlainText())
 def test_vault_contract_stub(self):
  from types import SimpleNamespace
  from unittest.mock import patch
  from neurowings.core.credential_store import write_key,read_key
  values={}
  fake=SimpleNamespace(set_password=lambda s,a,v:values.update({(s,a):v}),get_password=lambda s,a:values.get((s,a)),delete_password=lambda s,a:values.pop((s,a)),errors=SimpleNamespace(PasswordDeleteError=KeyError))
  with patch.dict(sys.modules,{'keyring':fake}):
   write_key('synthetic-test-key');self.assertEqual(read_key(),'synthetic-test-key');write_key('');self.assertEqual(read_key(),'')
 def test_no_torch_import_guard(self):
  import builtins
  from unittest.mock import patch
  original=builtins.__import__
  def blocked(name,*args,**kwargs):
   if name=='torch' or name.startswith('torch.'):raise ImportError('synthetic missing torch')
   return original(name,*args,**kwargs)
  namespace={'__name__':'models_without_torch'}
  with patch('builtins.__import__',blocked):exec(((ROOT/'neurowings/core/models.py')).read_text(encoding='utf-8'),namespace)
  self.assertFalse(namespace['TORCH_AVAILABLE']);self.assertIsNone(namespace['get_device']())
 def test_invalid_geometry(self):
  valid=[(1161,2838),(1810,2789),(1430,2787),(1244,2791),(1422,2668),(1506,2623),(1556,2628),(1404,2497)]
  for bad in [[(0,0)]*8,[(i,i) for i in range(8)],[(float('nan'),0)]+valid[1:],[(5000,0)]+valid[1:]]:
   wing=Wing(points=[WingPoint(x,y) for x,y in bad]);wing.analyze(image_height=4000,image_width=3000)
   self.assertFalse(wing.analysis.is_valid);self.assertTrue(wing.analysis.invalid_reason)
  wing=Wing(points=[WingPoint(x,y) for x,y in valid]);wing.analyze(image_height=4000,image_width=3000);self.assertTrue(wing.analysis.is_valid)
 def test_display_preserves_wing_identity(self):
  from unittest.mock import patch
  from neurowings.ui.main_window import MainWindow
  with patch.object(MainWindow,'_load_models'),patch.object(MainWindow,'_load_gpt_config'):
   window=MainWindow()
  first=Wing(points=[WingPoint(i+100,i+100) for i in range(8)])
  second=Wing(points=[WingPoint(i+10,i+10) for i in range(8)])
  window.current_image=ImageData(Path('test.jpg'),wings=[first,second],width=500,height=500)
  window._update_display();self.assertIs(window.current_image.wings[0],first)
  window._set_all_points_model('stage1');self.assertEqual(first.point_sources,['stage2']*8)
  window.close()
 def test_export_does_not_touch_tps(self):
  from unittest.mock import patch
  from PyQt5.QtWidgets import QFileDialog,QMessageBox
  with tempfile.TemporaryDirectory() as t:
   photo=Path(t)/'sample.jpg';tps=photo.with_suffix('.tps');tps.write_bytes(b'original TPS')
   widget=AnalysisWidget();widget.current_data=ImageData(photo);widget.aggregate_mode=False
   target=Path(t)/'sample.xlsx'
   with patch.object(QFileDialog,'getSaveFileName',return_value=(str(target),'')),patch.object(QMessageBox,'information'):
    widget._export_to_excel()
   import openpyxl
   self.assertIn('Крылья',openpyxl.load_workbook(target).sheetnames);self.assertEqual(tps.read_bytes(),b'original TPS')
   old=target.read_bytes()
   with patch.object(openpyxl.Workbook,'save',side_effect=OSError('synthetic disk failure')):
    with self.assertRaises(OSError):widget._do_export(target)
   self.assertEqual(target.read_bytes(),old)

 # === НОВЫЕ ТЕСТЫ v2.2.0 ===

 def _make_analyzed_wing(self, ci: float, dsa: float, hi: float, enabled: bool = True) -> Wing:
  """Создать тестовое крыло с заданными индексами (CI, DsA, HI)."""
  pts = [
   WingPoint(1161.0, 2838.0),
   WingPoint(1810.0, 2789.0),
   WingPoint(1430.0, 2787.0),
   WingPoint(1244.0, 2791.0),
   WingPoint(1422.0, 2668.0),
   WingPoint(1506.0, 2623.0),
   WingPoint(1556.0, 2628.0),
   WingPoint(1404.0, 2497.0),
  ]
  w = Wing(points=pts, is_enabled=enabled)
  possible, idx_valid = identify_breed(ci, dsa, hi)
  w.analysis = WingAnalysis(
   is_valid=True,
   CI=ci,
   DsA=dsa,
   HI=hi,
   breeds=possible,
   index_valid=idx_valid,
   is_identified=len(possible) > 0,
  )
  return w

 def test_colony_analysis_service_adaptive_breeds(self):
  """Проверка ColonyAnalysisService и адаптивной интерпретации для Carnica, Carpatica, Mellifera и пустой пробы."""
  from neurowings.core.colony_analysis import analyze_colony
  from neurowings.ui.interpretation_widget import InterpretationWidget

  # 1. Чистопородная выборка Carnica (CI~2.55, DsA~+2.2, HI~0.98)
  carnica_wings = [
   self._make_analyzed_wing(2.50 + (i % 5) * 0.02, 2.0 + (i % 4) * 0.2, 0.98 + (i % 3) * 0.01)
   for i in range(30)
  ]
  summary_carn = analyze_colony(carnica_wings, target_breed="Carnica", reanalyze_wings=False)
  self.assertEqual(summary_carn.eval_breed, "Carnica")
  self.assertGreaterEqual(summary_carn.total_score, 13)
  self.assertNotIn("Помесь", summary_carn.verdict_title)

  interp = InterpretationWidget()
  interp.set_target_breed("Carnica")
  interp.update_data(carnica_wings)
  text_carn = interp.text_edit.toPlainText()
  self.assertIn("Carnica", text_carn)
  self.assertNotIn("СИЛЬНАЯ МЕТИЗАЦИЯ", text_carn)

  # 2. Чистопородная выборка Carpatica (CI~2.55, DsA~+2.5, HI~0.88)
  carpatica_wings = [
   self._make_analyzed_wing(2.54 + (i % 4) * 0.02, 2.3 + (i % 4) * 0.15, 0.87 + (i % 3) * 0.01)
   for i in range(30)
  ]
  summary_carp = analyze_colony(carpatica_wings, target_breed="Carpatica", reanalyze_wings=False)
  self.assertEqual(summary_carp.eval_breed, "Carpatica")
  self.assertGreaterEqual(summary_carp.total_score, 13)

  # 3. Чистопородная выборка Mellifera (CI~1.62, DsA~-3.5, HI~0.83)
  mellifera_wings = [
   self._make_analyzed_wing(1.60 + (i % 4) * 0.02, -3.6 + (i % 4) * 0.15, 0.82 + (i % 3) * 0.01)
   for i in range(30)
  ]
  summary_mel = analyze_colony(mellifera_wings, target_breed="Mellifera", reanalyze_wings=False)
  self.assertEqual(summary_mel.dominant_breed, "Mellifera")
  self.assertGreaterEqual(summary_mel.total_score, 13)

  # 4. Выборка с identified == 0 (аномальные индексы вне всех пород): не должно быть фантомной Mellifera!
  unidentified_wings = [self._make_analyzed_wing(0.75, -15.0, 0.40) for _ in range(5)]
  summary_zero = analyze_colony(unidentified_wings, target_breed="auto", reanalyze_wings=False)
  self.assertEqual(summary_zero.identified, 0)
  self.assertEqual(summary_zero.dominant_breed_str, "-")
  self.assertEqual(summary_zero.ci_hyb_score + summary_zero.dsa_hyb_score + summary_zero.hi_hyb_score, 0)
  self.assertLessEqual(summary_zero.total_score, 0)

 def test_wing_disabled_excluded_from_statistics(self):
  """Отключение крыла чекбоксом (wing.is_enabled = False) исключает его из статистики семьи."""
  from neurowings.core.colony_analysis import analyze_colony
  good_wing = self._make_analyzed_wing(1.65, -3.2, 0.82, enabled=True)
  outlier_wing = self._make_analyzed_wing(3.20, 4.5, 1.05, enabled=False)

  summary = analyze_colony([good_wing, outlier_wing], reanalyze_wings=False)
  self.assertEqual(summary.total_wings_all, 2)
  self.assertEqual(summary.total, 1)
  self.assertEqual(summary.valid_count, 1)
  self.assertAlmostEqual(summary.ci.mean, 1.65, places=4)

 def test_pdf_passport_generation(self):
  """Генерация PDF-паспорта семьи (generate_pdf_passport) создаёт непустой PDF-файл."""
  from neurowings.core.pdf_passport import generate_pdf_passport
  wings = [
   self._make_analyzed_wing(2.52 + (i % 5) * 0.03, 2.1 + (i % 4) * 0.2, 0.84 + (i % 3) * 0.01)
   for i in range(25)
  ]
  with tempfile.TemporaryDirectory() as t:
   pdf_path = Path(t) / "passport.pdf"
   out = generate_pdf_passport(
    wings,
    pdf_path,
    sample_name="Улей №12 (Тест)",
    target_breed="Carnica",
   )
   self.assertTrue(out.exists())
   header = out.read_bytes()[:5]
   self.assertEqual(header, b"%PDF-")
   self.assertGreater(out.stat().st_size, 5000)

 def test_graphs_widget_2d_breed_map(self):
  """Проверка 2D-карты пород и всех 3 вариантов визуала графиков в GraphsWidget (включая Карташёв в. 2.5)."""
  from neurowings.ui.graphs_widget import GraphsWidget
  gw = GraphsWidget()
  wings = [
   self._make_analyzed_wing(1.65, -3.0, 0.82),
   self._make_analyzed_wing(2.55, 2.2, 0.85),
   self._make_analyzed_wing(2.48, 1.9, 0.96),
  ]
  # По умолчанию выбран 3-й вариант (индекс 2: Как в Excel «Порода по крыльям» Карташёва в. 2.5)
  self.assertEqual(gw.combo_chart_style.currentIndex(), 2)
  gw.update_graphs([1.65, 2.55, 2.48], [-3.0, 2.2, 1.9], [0.82, 0.85, 0.96], wing_numbers=[1, 2, 3], wings=wings)
  for lbl in (gw.graph_map_2d, gw.graph_ci, gw.graph_dsa, gw.graph_hi):
   self.assertIsNotNone(lbl._pixmap)
   self.assertFalse(lbl._pixmap.isNull())

  # Проверяем переключение всех 3 вариантов визуала (0: классика, 1: гистограмма + KDE, 2: Excel Карташёва)
  for style_idx in (0, 1, 2):
   gw.combo_chart_style.setCurrentIndex(style_idx)
   for lbl in (gw.graph_ci, gw.graph_dsa, gw.graph_hi):
    self.assertIsNotNone(lbl._pixmap)
    self.assertFalse(lbl._pixmap.isNull())

  # Проверяем выбор целевой породы для границ («Mellifera», «Carnica»)
  gw.set_target_breed("Mellifera")
  self.assertFalse(gw.graph_ci._pixmap.isNull())
  gw.set_target_breed("Carnica")
  self.assertFalse(gw.graph_ci._pixmap.isNull())

  # Переключение всех режимов верхней 2D-карты (0, 1, 2, 3)
  for mode_idx in (1, 2, 0):
   gw.combo_2d_mode.setCurrentIndex(mode_idx)
   self.assertFalse(gw.graph_map_2d.isHidden())
   self.assertIsNotNone(gw.graph_map_2d._pixmap)
   self.assertFalse(gw.graph_map_2d._pixmap.isNull())
  gw.combo_2d_mode.setCurrentIndex(3)
  self.assertTrue(gw.graph_map_2d.isHidden())

 def test_points_gt_preserved_on_point_moved(self):
  """Сохранение эталонных точек points_gt при ручном сдвиге точки через _on_point_moved."""
  from unittest.mock import patch
  from neurowings.ui.main_window import MainWindow
  with tempfile.TemporaryDirectory() as t:
   tps_path = Path(t) / "gt.tps"
   pts = [(1161.0, 2838.0), (1810.0, 2789.0), (1430.0, 2787.0), (1244.0, 2791.0),
          (1422.0, 2668.0), (1506.0, 2623.0), (1556.0, 2628.0), (1404.0, 2497.0)]
   img = ImageData(Path(t) / "gt.jpg", wings=[Wing(points=[WingPoint(x, y) for x, y in pts])], width=3000, height=4000)
   save_tps_from_image(img, tps_path)

   loaded = ImageData(Path(t) / "gt.jpg", width=3000, height=4000)
   load_tps_into_image(loaded, tps_path)
   self.assertEqual(len(loaded.wings[0].points_gt), 8)
   orig_gt_x = loaded.wings[0].points_gt[0].x

   with patch.object(MainWindow, '_load_models'), patch.object(MainWindow, '_load_gpt_config'):
    win = MainWindow()
   win.current_image = loaded
   win.images[str(loaded.path)] = loaded
   win._on_point_moved(0, 0, orig_gt_x + 50.0, 2800.0)

   # Рабочая точка изменилась, а эталон points_gt остался неизменным!
   self.assertEqual(loaded.wings[0].points[0].x, orig_gt_x + 50.0)
   self.assertEqual(loaded.wings[0].points_gt[0].x, orig_gt_x)
   # При переключении источника на 'gt' возвращается эталонная координата
   win._set_all_points_model('gt')
   active = loaded.wings[0].get_active_points()
   self.assertEqual(active[0][0], orig_gt_x)
   win.close()

 def test_short_vein_denominator_and_nan_save_protection(self):
  """Защита от коротких отрезков жилок (dist(P6, P7) < 0.5) и защита от NaN при сохранении."""
  pts = [
   (1161.0, 2838.0),
   (1810.0, 2789.0),
   (1430.0, 2787.0),
   (1244.0, 2791.0),
   (1422.0, 2668.0),
   (1506.0, 2623.0),
   (1506.1, 2623.1),  # P7 почти совпадает с P6 (dist ~ 0.14 < 0.5)
   (1404.0, 2497.0),
  ]
  wing = Wing(points=[WingPoint(x, y) for x, y in pts])
  wing.analyze(image_height=4000, image_width=3000)
  self.assertFalse(wing.analysis.is_valid)
  self.assertIn("жилки", wing.analysis.invalid_reason)

  # Защита от сохранения NaN в TPS
  with tempfile.TemporaryDirectory() as t:
   p = Path(t) / "nan.tps"
   nan_wing = Wing(points=[WingPoint(float('nan'), 10.0)] + [WingPoint(i + 1.0, i + 2.0) for i in range(7)])
   d = ImageData(Path("nan.jpg"), wings=[nan_wing], width=100, height=100)
   with self.assertRaises(ValueError):
    save_tps_from_image(d, p)

  # Проверка классов Руттнера и конвертации в проценты Алпатова
  self.assertAlmostEqual(ci_to_alpatov_classic(2.0), 50.0, places=4)
  ruttner = calculate_ruttner_classes([-3.5, 0.0, 2.5])
  self.assertEqual(ruttner["minus"], 1)
  self.assertEqual(ruttner["zero"], 1)
  self.assertEqual(ruttner["plus"], 1)

 def test_hardware_profiler_and_adaptive_canvas(self):
  """Проверка HardwareProfiler (4 режима мощности, TTA) и адаптации точек для больших сканов / 5K экранов."""
  from unittest.mock import patch
  from neurowings.core.hardware_profiler import HardwareProfiler
  from neurowings.ui.main_window import MainWindow

  specs = HardwareProfiler.detect_specs()
  self.assertGreaterEqual(specs.logical_cores, 1)
  self.assertGreater(specs.ram_total_gb, 0.5)

  p_ultra = HardwareProfiler.apply_profile("ultra_quality")
  self.assertTrue(p_ultra.use_tta)
  self.assertEqual(len(p_ultra.tta_scales), 3)
  self.assertEqual(p_ultra.det_imgsz, 1280)

  p_turbo = HardwareProfiler.apply_profile("turbo_speed")
  self.assertFalse(p_turbo.use_tta)
  self.assertGreaterEqual(p_turbo.pose_batch_size, 16)

  p_eco = HardwareProfiler.apply_profile("eco")
  self.assertEqual(p_eco.pose_batch_size, 4)
  self.assertTrue(p_eco.aggressive_gc)

  p_auto = HardwareProfiler.apply_profile("auto")
  self.assertIn(p_auto.mode, ("auto",))

  # Проверка точного размера точек (radius <= 1.0 px = диаметр <= 2.0 px) и невидимой зоны захвата мыши
  with patch.object(MainWindow, '_load_models'), patch.object(MainWindow, '_load_gpt_config'):
   win = MainWindow()
  pts = [(1161.0, 2838.0), (1810.0, 2789.0), (1430.0, 2787.0), (1244.0, 2791.0),
         (1422.0, 2668.0), (1506.0, 2623.0), (1556.0, 2628.0), (1404.0, 2497.0)]
  w = Wing(points=[WingPoint(x, y) for x, y in pts])
  win.current_image = ImageData(Path("huge_scan.jpg"), wings=[w], width=9359, height=3842)
  win._update_display()
  self.assertEqual(len(win.point_items), 8)
  self.assertLessEqual(win.point_items[0].radius, 1.0)
  self.assertGreaterEqual(win.point_items[0].hit_radius, 6.0)
  win.close()

 def test_kartashov_v25_parity_and_image_rotation(self):
  """Проверка 1:1 совпадения с Excel Карташёва в. 2.5, калибровки точек по Рис. 15 и поворота скана в UI."""
  from unittest.mock import patch
  from PIL import Image
  from neurowings.ui.main_window import MainWindow
  from neurowings.workers.processing import ProcessingWorker
  from PyQt5.QtWidgets import QListWidgetItem
  from PyQt5.QtCore import Qt

  # 1. Калибровка точек 3, 4, 6 по Рис. 15 Карташёва
  pts = [(1161.0, 2838.0), (1810.0, 2789.0), (1430.0, 2787.0), (1244.0, 2791.0),
         (1422.0, 2668.0), (1506.0, 2623.0), (1556.0, 2628.0), (1404.0, 2497.0)]
  cal = ProcessingWorker._apply_kartashov_vein_axis_calibration(pts)
  self.assertEqual(len(cal), 8)
  self.assertGreater(cal[3][0], pts[3][0])  # Точка 4 смещается вправо к пересечению осей жилок
  self.assertGreater(cal[2][0], pts[2][0])  # Точка 3 смещается вправо к пересечению осей жилок

  # 2. Поворот скана 90° / 180° / отражение в MainWindow
  with tempfile.TemporaryDirectory() as t:
   img_p = Path(t) / "scan.jpg"
   Image.new("RGB", (200, 100), color=(240, 240, 240)).save(img_p)
   with patch.object(MainWindow, '_load_models'), patch.object(MainWindow, '_load_gpt_config'):
    win = MainWindow()
   d = ImageData(img_p, wings=[Wing(points=[WingPoint(10.0, 20.0) for _ in range(8)])], width=200, height=100)
   win.images[str(img_p)] = d
   win.current_image = d
   item = QListWidgetItem(img_p.name)
   item.setData(Qt.UserRole, str(img_p))
   win.file_list.addItem(item)
   win.file_list.setCurrentItem(item)

   win._rotate_current_image_cw()
   self.assertEqual((win.current_image.width, win.current_image.height), (100, 200))
   self.assertAlmostEqual(win.current_image.wings[0].points[0].x, 79.0)
   self.assertAlmostEqual(win.current_image.wings[0].points[0].y, 10.0)
   win.close()

 def test_find_best_bees_and_highlight(self):
  """Проверка тройной фильтрации find_best_bees (CI→DsA→HI) и подсветки в AnalysisWidget."""
  from unittest.mock import patch
  from PyQt5.QtWidgets import QMessageBox
  from neurowings.core.colony_analysis import find_best_bees

  # Ядро семьи: 12 крыльев Carnica в одном классе (CI~2.45, DsA~+2.1, HI~0.96)
  core_wings = [self._make_analyzed_wing(2.45, 2.1, 0.96, enabled=True) for _ in range(12)]
  # Выбросы по CI (Mellifera), по DsA и по HI + одно отключённое крыло в пике
  outlier_ci = self._make_analyzed_wing(1.60, 2.1, 0.96, enabled=True)
  outlier_dsa = self._make_analyzed_wing(2.45, -4.5, 0.96, enabled=True)
  outlier_hi = self._make_analyzed_wing(2.45, 2.1, 0.72, enabled=True)
  disabled_core = self._make_analyzed_wing(2.45, 2.1, 0.96, enabled=False)

  wings = core_wings + [outlier_ci, outlier_dsa, outlier_hi, disabled_core]
  best = find_best_bees(wings)
  self.assertEqual(best, list(range(12)))
  self.assertEqual(find_best_bees([]), [])

  # Проверка кнопки «🏆 Лучшие пчёлы» в обычном режиме (ImageData) и aggregate_mode (list)
  aw = AnalysisWidget()
  img_data = ImageData(Path("colony.jpg"), wings=wings, width=1000, height=1000)
  img_data.analyze_all_wings = lambda: None
  aw.update_statistics(img_data)
  with patch.object(QMessageBox, "information") as mock_info:
   aw._highlight_best_bees()
   self.assertTrue(mock_info.called)
   msg_text = mock_info.call_args[0][2]
   self.assertIn("Породное ядро семьи", msg_text)
   self.assertIn("2.450", msg_text)
  # Первая строка (ядро) выделена золотистым цветом, строка с выбросом (12) — нет
  self.assertEqual(aw.results_table.item(0, 0).background().color().name().lower(), "#fff3bf")
  self.assertNotEqual(aw.results_table.item(12, 0).background().color().name().lower(), "#fff3bf")

  # В режиме aggregate_mode (список крыльев) не должно быть AttributeError
  aw.update_statistics(wings)
  with patch.object(QMessageBox, "information") as mock_info:
   aw._highlight_best_bees()
   self.assertTrue(mock_info.called)

 def test_mating_mode_purebred_vs_free_mated(self):
  """Проверка переключателя Чистопородная / Свободноспаренная (±15% к границам породы)."""
  from neurowings.ui.interpretation_widget import InterpretationWidget
  from neurowings.core.colony_analysis import analyze_colony

  interp = InterpretationWidget()
  self.assertEqual(interp.get_mating_mode(), "purebred")

  # Carpatica CI стандарт: 2.30..3.00 (span=0.70). Значение 2.22 ниже 2.30:
  # В режиме purebred (lo=2.30) -> 2.22 попадает в warn ("Небольшое отклонение").
  txt_pure, state_pure = interp._evaluate_index_for_breed(2.22, "Carpatica", "CI")
  self.assertEqual(state_pure, "warn")
  self.assertNotIn("(свободн.)", txt_pure)

  # Переключаем на Свободноспаренная (free_mated): lo расширяется до 2.30 - 0.105 = 2.195 -> state="good"
  idx_free = interp.mating_combo.findData("free_mated")
  interp.mating_combo.setCurrentIndex(idx_free)
  self.assertEqual(interp.get_mating_mode(), "free_mated")
  txt_free, state_free = interp._evaluate_index_for_breed(2.22, "Carpatica", "CI")
  self.assertEqual(state_free, "good")
  self.assertIn("(свободн.)", txt_free)

  # Проверка analyze_colony с mating_mode="free_mated" vs "purebred"
  wings = [self._make_analyzed_wing(2.22, 2.5, 0.90) for _ in range(10)]
  res_pure = analyze_colony(wings, target_breed="Carpatica", reanalyze_wings=False, mating_mode="purebred")
  res_free = analyze_colony(wings, target_breed="Carpatica", reanalyze_wings=False, mating_mode="free_mated")
  self.assertEqual(len(res_pure.wings_in_eval_breed), 0)
  self.assertEqual(len(res_free.wings_in_eval_breed), 10)
  self.assertIn("свободноспаренная матка", res_free.verdict_title)

 def test_cursors_keyboard_placement_and_minimap(self):
  """Проверка контрастных курсоров, расстановки по Space/Enter и миникарты MiniMapWidget."""
  from unittest.mock import patch
  from PyQt5.QtWidgets import QGraphicsScene
  from PyQt5.QtCore import Qt, QEvent, QPoint, QPointF
  from PyQt5.QtGui import QKeyEvent, QMouseEvent
  from neurowings.ui.graphics_view import ZoomableGraphicsView, _get_cached_cursors
  from neurowings.ui.main_window import MainWindow

  # 1. Проверка кэшированных контрастных курсоров (25x25 с прозрачным центром 12,12)
  c_edit, c_add, c_bbox = _get_cached_cursors()
  for cur in (c_edit, c_add, c_bbox):
   self.assertEqual(cur.shape(), Qt.BitmapCursor)
   self.assertFalse(cur.pixmap().isNull())
   self.assertEqual((cur.pixmap().width(), cur.pixmap().height()), (25, 25))
   img = cur.pixmap().toImage()
   self.assertEqual(img.pixelColor(12, 12).alpha(), 0)

  scene = QGraphicsScene(0, 0, 2000, 1500)
  view = ZoomableGraphicsView(scene)
  view.resize(800, 600)
  view.show()
  app.processEvents()

  for mode, expected_shape in [
   (EditMode.VIEW, Qt.OpenHandCursor),
   (EditMode.EDIT, Qt.BitmapCursor),
   (EditMode.ADD, Qt.BitmapCursor),
   (EditMode.BBOX, Qt.BitmapCursor),
   (EditMode.VIEW, Qt.OpenHandCursor),
  ]:
   view.set_edit_mode(mode)
   self.assertEqual(view.cursor().shape(), expected_shape)
   self.assertEqual(view.viewport().cursor().shape(), expected_shape)

  # 2. Клавиатурная расстановка точек по Space/Enter в режиме ADD + защита от автоповтора
  clicked_coords = []
  view.scene_clicked.connect(lambda x, y: clicked_coords.append((x, y)))
  view.set_edit_mode(EditMode.ADD)
  view._last_mouse_pos = QPoint(250, 200)
  view.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_Space, Qt.NoModifier))
  self.assertEqual(len(clicked_coords), 1)
  # Автоповтор при зажатом пробеле игнорируется
  view.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_Space, Qt.NoModifier, " ", True, 1))
  self.assertEqual(len(clicked_coords), 1)
  view.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_Return, Qt.NoModifier))
  self.assertEqual(len(clicked_coords), 2)

  # Клавиатурное создание рамки в режиме BBOX (два нажатия Space)
  created_bboxes = []
  view.bbox_created.connect(lambda x1, y1, x2, y2: created_bboxes.append((x1, y1, x2, y2)))
  view.set_edit_mode(EditMode.BBOX)
  view._last_mouse_pos = QPoint(100, 100)
  view.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_Space, Qt.NoModifier))
  self.assertIsNotNone(view._bbox_start)
  view._last_mouse_pos = QPoint(300, 260)
  view.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_Space, Qt.NoModifier))
  self.assertIsNone(view._bbox_start)
  self.assertEqual(len(created_bboxes), 1)

  # 3. Миникарта MiniMapWidget: показ/скрытие, ресайз, зум и навигация кликом
  self.assertFalse(hasattr(view, "_minimap") and view._minimap is not None)
  view.toggle_minimap()
  self.assertIsNotNone(view._minimap)
  self.assertTrue(view._minimap.isVisible())

  # Проверка позиционирования в правом верхнем углу вьюпорта (не перекрывает скроллбары)
  vp_w = view.viewport().width()
  self.assertEqual(view._minimap.x(), vp_w - view._minimap.width() - 8)
  self.assertEqual(view._minimap.y(), 8)

  # При ресайзе окна миникарта перепозиционируется и не уходит в отрицательные координаты
  view.resize(1000, 700)
  app.processEvents()
  self.assertEqual(view._minimap.x(), view.viewport().width() - view._minimap.width() - 8)

  # Навигация по клику на миникарте центрирует вид
  view.scale(3.0, 3.0)
  nav_targets = []
  view._minimap.navigation_requested.connect(lambda sx, sy: nav_targets.append((sx, sy)))
  press_ev = QMouseEvent(
   QEvent.MouseButtonPress,
   QPointF(view._minimap.width() / 2, view._minimap.height() / 2),
   Qt.LeftButton, Qt.LeftButton, Qt.NoModifier
  )
  view._minimap.mousePressEvent(press_ev)
  view._minimap.mouseReleaseEvent(press_ev)
  self.assertEqual(len(nav_targets), 1)
  self.assertAlmostEqual(nav_targets[0][0], 1000.0, delta=50.0)
  self.assertAlmostEqual(nav_targets[0][1], 750.0, delta=50.0)

  # Повторный toggle скрывает миникарту
  view.toggle_minimap()
  self.assertFalse(view._minimap.isVisible())
  view.close()

  # Проверка интеграции с MainWindow._toggle_minimap
  with patch.object(MainWindow, "_load_models"), patch.object(MainWindow, "_load_gpt_config"):
   win = MainWindow()
  win._toggle_minimap()
  self.assertTrue(hasattr(win.view, "_minimap") and win.view._minimap is not None)
  win.close()

 def test_github_releases_updater_and_update_tab(self):
  """Проверка парсинга GitHub Releases API JSON, скачивания с/без SHA256, запуска скрипта и вкладки «🔄 Обновление»."""
  import hashlib
  import io
  import json
  from unittest.mock import patch, MagicMock
  from PyQt5.QtWidgets import QMessageBox
  from neurowings.ui.main_window import MainWindow
  from neurowings.core.update_manager import (
   normalize_update_info,
   fetch_update_feed,
   download_update,
   launch_windows_update_script,
   is_newer_version,
   UpdateError,
  )

  # 1. Парсинг ответа GitHub Releases API (с полем digest у ассета .exe и markdown body)
  from neurowings.core.constants import APP_VERSION
  from neurowings.core.update_manager import parse_semver
  base_maj, base_min, base_pat = parse_semver(APP_VERSION) or (2, 5, 0)
  future_ver = f"{base_maj}.{base_min + 1}.0"
  future_patch_ver = f"{base_maj}.{base_min + 1}.1"
  fallback_ver = f"{base_maj}.{base_min}.{base_pat + 5}"
  sample_sha = "a077e85583a22be9fb8348fb8c635bd22d2deff705fd355fa35fa675fa0b7db8"
  gh_payload = {
   "url": "https://api.github.com/repos/fokper4-max/neurowings/releases/999",
   "html_url": f"https://github.com/fokper4-max/neurowings/releases/tag/v{future_ver}",
   "tag_name": f"v{future_ver}",
   "name": f"НейроКрылья v{future_ver} - Автообновление с GitHub",
   "published_at": "2026-12-10T18:30:00Z",
   "body": f"### Что нового в v{future_ver}\n- **Автообновление** с GitHub Releases\n- Вкладка «🔄 Обновление» в главном окне\n",
   "assets": [
    {
     "name": f"NeuroWings-{future_ver}.exe",
     "size": 150000000,
     "browser_download_url": f"https://github.com/fokper4-max/neurowings/releases/download/v{future_ver}/NeuroWings-{future_ver}.exe",
     "digest": f"sha256:{sample_sha}",
    }
   ],
  }
  info = normalize_update_info(gh_payload, "https://api.github.com/repos/fokper4-max/neurowings/releases/latest")
  self.assertEqual(info["version"], future_ver)
  self.assertTrue(is_newer_version(info["version"], APP_VERSION))
  self.assertEqual(
   info["download_url"],
   f"https://github.com/fokper4-max/neurowings/releases/download/v{future_ver}/NeuroWings-{future_ver}.exe",
  )
  self.assertEqual(info["sha256"], sample_sha)
  self.assertEqual(info["published_at"], "2026-12-10")
  self.assertEqual(info["source"], "github")
  self.assertIn("Автообновление с GitHub Releases", info["notes"])

  # 2. Извлечение SHA256 из текста body релиза, если поле digest отсутствует
  gh_payload_body_sha = {
   "tag_name": f"v{future_patch_ver}",
   "body": f"- Исправления ошибок\nSHA256: `{sample_sha.upper()}`",
   "assets": [
    {
     "name": f"NeuroWings-{future_patch_ver}.exe",
     "browser_download_url": f"https://github.com/fokper4-max/neurowings/releases/download/v{future_patch_ver}/NeuroWings-{future_patch_ver}.exe",
    }
   ],
  }
  info_body_sha = normalize_update_info(gh_payload_body_sha)
  self.assertEqual(info_body_sha["version"], future_patch_ver)
  self.assertEqual(info_body_sha["sha256"], sample_sha)

  # 3. fetch_update_feed пробует GitHub API и при ошибке переключается на резервный update-feed.json
  fallback_payload = {
   "version": fallback_ver,
   "url": f"https://193-124-117-175.nip.io/downloads/neurowings/NeuroWings-{fallback_ver}.exe",
   "sha256": sample_sha,
   "notes": ["Резервный канал обновлений"],
  }
  call_urls = []
  def fake_urlopen(req, timeout=8, context=None):
   url = req.full_url if hasattr(req, "full_url") else str(req)
   call_urls.append(url)
   if "api.github.com" in url:
    raise OSError("GitHub API temporarily unreachable")
   resp = MagicMock()
   resp.read.return_value = json.dumps(fallback_payload).encode("utf-8")
   resp.__enter__.return_value = resp
   resp.__exit__.return_value = False
   return resp

  with patch("neurowings.core.update_manager.urlopen", side_effect=fake_urlopen):
   fb_info = fetch_update_feed("")
  self.assertEqual(fb_info["version"], fallback_ver)
  self.assertGreaterEqual(len(call_urls), 2)
  self.assertIn("api.github.com", call_urls[0])

  # 4. download_update: проверка с SHA256 и fallback для GitHub без SHA256 (проверка MZ + размера > 1 МБ)
  with tempfile.TemporaryDirectory() as t:
   fake_exe_bytes = b"MZ" + (b"\x90" * (1_050_000))
   fake_sha = hashlib.sha256(fake_exe_bytes).hexdigest()

   def fake_dl_open(req, timeout=30, context=None):
    bio = io.BytesIO(fake_exe_bytes)
    bio.headers = {"Content-Length": str(len(fake_exe_bytes))}
    bio.__enter__ = lambda s=bio: s
    bio.__exit__ = lambda *a: False
    return bio

   dest1 = Path(t) / "NeuroWings-sha.exe"
   with patch("neurowings.core.update_manager.urlopen", side_effect=fake_dl_open):
    out1 = download_update(
     {"download_url": f"https://github.com/fokper4-max/neurowings/releases/download/v{future_ver}/NW.exe", "sha256": fake_sha},
     dest1,
    )
   self.assertTrue(out1.exists())
   self.assertEqual(out1.stat().st_size, len(fake_exe_bytes))

   # Скачивание с GitHub без SHA256 проходит благодаря проверке PE-заголовка MZ и размера > 1 МБ
   dest2 = Path(t) / "NeuroWings-nosha.exe"
   with patch("neurowings.core.update_manager.urlopen", side_effect=fake_dl_open):
    out2 = download_update(
     {"download_url": f"https://github.com/fokper4-max/neurowings/releases/download/v{future_ver}/NW.exe", "sha256": ""},
     dest2,
    )
   self.assertTrue(out2.exists())

   # А со стороннего домена без SHA256 - блокируется
   with self.assertRaises(UpdateError):
    download_update(
     {"download_url": "https://example.com/NW.exe", "sha256": ""},
     Path(t) / "bad.exe",
    )

   # 5. launch_windows_update_script: прямой запуск без RunAs при праве записи и fallback с RunAs при запрете
   script_p = Path(t) / "apply_update.ps1"
   script_p.write_text("# test", encoding="utf-8")
   target_exe = Path(t) / "NeuroWings.exe"
   with patch("neurowings.core.update_manager.os.access", return_value=True), \
        patch("neurowings.core.update_manager.subprocess.Popen") as mock_popen, \
        patch("neurowings.core.update_manager.subprocess.run") as mock_run:
    launch_windows_update_script(script_p, target_exe)
    self.assertTrue(mock_popen.called)
    self.assertFalse(mock_run.called)

   with patch("neurowings.core.update_manager.os.access", return_value=False), \
        patch("neurowings.core.update_manager.subprocess.Popen") as mock_popen, \
        patch("neurowings.core.update_manager.subprocess.run") as mock_run:
    launch_windows_update_script(script_p, target_exe)
    self.assertFalse(mock_popen.called)
    self.assertTrue(mock_run.called)

  # 6. Проверка вкладки «🔄 Обновление» и всплывающего окна Да/Нет в MainWindow
  with tempfile.TemporaryDirectory() as home_tmp:
   with patch.object(Path, "home", return_value=Path(home_tmp)), \
        patch("neurowings.ui.main_window.sys.platform", "win32"), \
        patch.object(MainWindow, "_load_models"), \
        patch.object(MainWindow, "_load_gpt_config"):
    win = MainWindow()
    try:
     tab_idx = win.tab_widget.indexOf(win.update_tab)
     self.assertGreaterEqual(tab_idx, 0)
     self.assertEqual(win.tab_widget.tabText(tab_idx), "🔄 Обновление")
     self.assertFalse(win.btn_install_update.isEnabled())

     # Симулируем приход новой версии (новее APP_VERSION) и ответ «Нет»
     info_new = dict(info)
     info_new["update_available"] = True
     with patch.object(QMessageBox, "question", return_value=QMessageBox.No) as mock_q:
      win._on_update_check_finished(info_new, manual=True)
      self.assertTrue(mock_q.called)

     # Вкладка обновилась, получила индикатор 🔴, кнопка скачивания стала активной!
     self.assertEqual(win.tab_widget.tabText(tab_idx), "🔄 Обновление 🔴")
     self.assertTrue(win.btn_install_update.isEnabled())
     self.assertIn(future_ver, win.lbl_update_latest_ver.text())
     self.assertIn("Автообновление с GitHub Releases", win.txt_update_notes.toPlainText())

     # Проверка прогресс-бара на вкладке «🔄 Обновление»
     win.update_tab_progress_box.setVisible(True)
     win._on_update_download_progress(50 * 1024 * 1024, 100 * 1024 * 1024)
     self.assertEqual(win.update_tab_progress_bar.value(), 50)
     self.assertIn("50%", win.lbl_update_progress_status.text())

     # Симулируем проверку, когда установлена актуальная версия (APP_VERSION)
     info_same = dict(info)
     info_same["version"] = APP_VERSION
     info_same["update_available"] = False
     win._on_update_check_finished(info_same, manual=False)
     self.assertEqual(win.tab_widget.tabText(tab_idx), "🔄 Обновление")
     self.assertFalse(win.btn_install_update.isEnabled())
    finally:
     win.close()

 def test_tps_tpsdig2_excel_sync_and_p4_p5_p7_calibration(self):
  """Проверка 100% сквозной синхронизации NeuroWings <-> TPS <-> tpsDig2 <-> Excel в. 2.5 и калибровки точек 4, 5, 7, 8."""
  from unittest.mock import patch
  from PIL import Image
  from PyQt5.QtWidgets import QListWidgetItem
  from PyQt5.QtCore import Qt
  from neurowings.ui.main_window import MainWindow
  from neurowings.workers.processing import ProcessingWorker

  # 1. Проверка геометрической доводки точек 3, 4, 5, 6, 7, 8 (OpenCV-координаты: Y вниз, P8 ниже оси P1-P2)
  pts = [
   (1161.0, 2838.0), (1810.0, 2789.0), (1430.0, 2787.0), (1244.0, 2791.0),
   (1422.0, 2668.0), (1506.0, 2623.0), (1556.0, 2628.0), (1404.0, 2497.0),
  ]
  pts_cv = [(x, 4000.0 - y) for x, y in pts]
  cal = ProcessingWorker._apply_kartashov_vein_axis_calibration(pts_cv)
  self.assertEqual(len(cal), 8)
  self.assertGreater(cal[3][0], pts_cv[3][0])
  self.assertGreater(cal[2][0], pts_cv[2][0])
  self.assertLess(cal[4][1], pts_cv[4][1])
  self.assertGreater(cal[6][1], pts_cv[6][1])
  # На зеркальном по вертикали крыле (P8 выше оси P1-P2) сдвиги P5/P7 сохраняют направление относительно P8.
  cal_flip = ProcessingWorker._apply_kartashov_vein_axis_calibration(pts)
  self.assertGreater(cal_flip[4][1], pts[4][1])
  self.assertLess(cal_flip[6][1], pts[6][1])

  # 2. Сквозная проверка целочисленного квантования (1:1 с tpsDig2 TImageEnVect) и автосохранения .tps
  with tempfile.TemporaryDirectory() as t:
   img_p = Path(t) / "092_B.jpg"
   tps_p = Path(t) / "092_B.tps"
   Image.new("RGB", (3000, 4000), color=(245, 245, 245)).save(img_p)

   with patch.object(MainWindow, "_load_models"), patch.object(MainWindow, "_load_gpt_config"):
    win = MainWindow()

   img_data = ImageData(img_p, width=3000, height=4000)
   win.images[str(img_p)] = img_data
   win.current_image = img_data
   item = QListWidgetItem(f"○ 1) {img_p.name}")
   item.setData(Qt.UserRole, str(img_p))
   win.file_list.addItem(item)
   win.file_list.setCurrentItem(item)

   w1 = Wing(points=[WingPoint(x + 0.37, y + 0.62) for x, y in pts])
   w2 = Wing(points=[WingPoint(x + 10.41, y + 20.19) for x, y in pts])
   win._on_finished({str(img_p): [w1, w2]})

   self.assertTrue(tps_p.exists())
   tps_text = tps_p.read_text(encoding="cp1251")
   self.assertIn("LM=16", tps_text)
   self.assertIn("ID=0", tps_text)
   self.assertIn(",00000", tps_text)

   reloaded = ImageData(img_p, width=3000, height=4000)
   load_tps_into_image(reloaded, tps_p)
   reloaded.analyze_all_wings()
   for wa, wb in zip(win.current_image.wings, reloaded.wings):
    self.assertAlmostEqual(wa.analysis.CI, wb.analysis.CI, places=12)
    self.assertAlmostEqual(wa.analysis.DsA, wb.analysis.DsA, places=12)
    self.assertAlmostEqual(wa.analysis.HI, wb.analysis.HI, places=12)

   win._on_point_moved(0, 3, 1250.4, 2790.6)
   self.assertEqual(win.current_image.wings[0].points[3].x, 1250.0)
   self.assertEqual(win.current_image.wings[0].points[3].y, 2791.0)
   reloaded2 = ImageData(img_p, width=3000, height=4000)
   load_tps_into_image(reloaded2, tps_p)
   self.assertEqual(reloaded2.wings[0].points[3].x, 1250.0)
   self.assertEqual(reloaded2.wings[0].points[3].y, 2791.0)

   win.current_image.wings[1].is_enabled = False
   win._auto_save_tps(win.current_image)
   tps_text_after_disable = tps_p.read_text(encoding="cp1251")
   self.assertIn("LM=8", tps_text_after_disable)

   # 3. Проверка Zero Silent Overwrite для старых .tps с дробными координатами и ID=1 (файл на диске НЕ меняется при открытии!)
   import hashlib as _hl
   legacy_tps = Path(t) / "legacy_broken.tps"
   legacy_img = Path(t) / "legacy_broken.jpg"
   Image.new("RGB", (5462, 15403), color=(240, 240, 240)).save(legacy_img)
   legacy_lines = ["LM=8"] + [f"{2251.37247 + k:.5f} {14787.50652 - k:.5f}".replace(".", ",") for k in range(8)] + [
    f"IMAGE={legacy_img.name}", "ID=1"
   ]
   legacy_raw = ("\r\n".join(legacy_lines) + "\r\n").encode("cp1251")
   legacy_tps.write_bytes(legacy_raw)
   legacy_sha = _hl.sha256(legacy_raw).hexdigest()
   self.assertTrue(win._tps_file_needs_excel_repair(legacy_tps))

   legacy_data = ImageData(legacy_img)
   win._load_tps_for_image(legacy_data, legacy_tps)
   # При открытии файл на диске остался неизменным байт-в-байт!
   self.assertEqual(_hl.sha256(legacy_tps.read_bytes()).hexdigest(), legacy_sha)
   self.assertTrue(legacy_data.is_external_tps)
   # Явное сохранение с create_backup=True создаёт .bak с оригиналом и записывает исправленные целые координаты с сохранением исходного ID
   save_tps_from_image(legacy_data, legacy_tps, create_backup=True)
   self.assertEqual(_hl.sha256(legacy_tps.with_name(legacy_tps.name + ".bak").read_bytes()).hexdigest(), legacy_sha)
   self.assertFalse(win._tps_file_needs_excel_repair(legacy_tps))
   repaired_text = legacy_tps.read_text(encoding="cp1251")
   self.assertIn("2251,00000 14788,00000", repaired_text)
   self.assertIn("ID=1", repaired_text)
   self.assertNotIn("ID=0", repaired_text)
   win.close()

 def test_excel_roundup_score_and_onefile_updater_script(self):
  """Проверка формулы 5 + ROUNDUP((ROUND(P,3)-100%)/10%, 0) как в Excel Анализ!D15 и цикла ожидания блокировки файла в PowerShell."""
  from neurowings.core.colony_analysis import _excel_roundup_score
  from neurowings.core.update_manager import create_windows_update_script
  self.assertEqual(_excel_roundup_score(100.0), 5)
  self.assertEqual(_excel_roundup_score(92.2), 4)
  self.assertEqual(_excel_roundup_score(63.9), 1)
  self.assertEqual(_excel_roundup_score(61.9), 1)
  self.assertEqual(_excel_roundup_score(59.9), 0)
  self.assertEqual(_excel_roundup_score(15.5), -4)
  self.assertEqual(_excel_roundup_score(0.0), -5)

  with tempfile.TemporaryDirectory() as t:
   src = Path(t) / "NeuroWings-2.2.2.exe"
   dst = Path(t) / "NeuroWings.exe"
   ps1 = create_windows_update_script(src, dst, 99999)
   ps1_text = ps1.read_text(encoding="utf-8-sig")
   self.assertIn("for ($attempt = 1; $attempt -le 40; $attempt++)", ps1_text)
   self.assertIn("Start-Sleep -Milliseconds 1200", ps1_text)

 def test_remove_files_and_empty_state_in_left_panel(self):
  """Удаление файлов из левого списка, пустое состояние, повторная загрузка и режим одиночного крыла."""
  from unittest.mock import patch
  from PIL import Image
  from PyQt5.QtCore import Qt
  from PyQt5.QtWidgets import QMessageBox
  from neurowings.ui.main_window import MainWindow

  pts1 = [
   (20.0, 60.0), (80.0, 55.0), (45.0, 54.0), (30.0, 56.0),
   (44.0, 40.0), (52.0, 35.0), (58.0, 36.0), (42.0, 22.0),
  ]
  pts2 = [
   (25.0, 62.0), (85.0, 58.0), (50.0, 56.0), (34.0, 58.0),
   (48.0, 42.0), (57.0, 36.0), (63.0, 37.0), (46.0, 23.0),
  ]

  with tempfile.TemporaryDirectory() as t:
   p1 = Path(t) / "a_file1.jpg"
   p2 = Path(t) / "b_file2.jpg"
   p3 = Path(t) / "c_file3.jpg"
   for p, col in ((p1, (240, 240, 240)), (p2, (235, 235, 240)), (p3, (240, 235, 235))):
    Image.new("RGB", (120, 90), color=col).save(p)

   with patch.object(MainWindow, "_load_models"), patch.object(MainWindow, "_load_gpt_config"):
    win = MainWindow()
   try:
    win._load_file_paths([p1, p2, p3])
    self.assertTrue(hasattr(win, "btn_remove_file"))
    self.assertTrue(win.left_panel.isAncestorOf(win.btn_remove_file))
    self.assertEqual(win.file_list.count(), 3)
    self.assertEqual(Path(win.current_image.path), p1)

    # Ставим 1 крыло в 1-й файл и делаем правку (запись в _undo_stack)
    w1 = Wing(points=[WingPoint(x, y, True) for x, y in pts1], point_sources=["manual"] * 8)
    win.current_image.wings = [w1]
    win.current_image.analyze_all_wings()
    win._remember_edit()
    win.current_image.is_modified = True
    win._update_display()
    self.assertTrue(any(str(p) == str(p1) for p, _ in win._undo_stack))

    # Удаляем текущий файл из списка (файл на диске остается нетронутым)
    with patch.object(QMessageBox, "question", return_value=QMessageBox.Discard) as mock_q:
     win._remove_current_file()
     self.assertTrue(mock_q.called)

    self.assertEqual(win.file_list.count(), 2)
    self.assertEqual(len(win.images), 2)
    self.assertIn("1)", win.file_list.item(0).text())
    self.assertIn(p2.name, win.file_list.item(0).text())
    self.assertIn("2)", win.file_list.item(1).text())
    self.assertIn(p3.name, win.file_list.item(1).text())
    self.assertIsNotNone(win.current_image)
    self.assertEqual(Path(win.current_image.path), p2)
    self.assertFalse(any(str(p) == str(p1) for p, _ in win._undo_stack))
    self.assertTrue(p1.exists())

    # Отмечаем оставшиеся 2 файла галочками и убираем через _remove_files_action
    for row in range(win.file_list.count()):
     win.file_list.item(row).setCheckState(Qt.Checked)
    with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes) as mock_q:
     win._remove_files_action()
     self.assertTrue(mock_q.called)

    self.assertEqual(win.file_list.count(), 0)
    self.assertIsNone(win.current_image)
    self.assertEqual(len(win.images), 0)
    self.assertEqual(win.lbl_wings_count.text(), "Крыльев: 0")
    self.assertTrue(p2.exists())
    self.assertTrue(p3.exists())

    # Загружаем файл снова в то же окно - отображение и _update_display работают без RuntimeError
    win._load_file_paths([p1])
    self.assertEqual(win.file_list.count(), 1)
    self.assertEqual(Path(win.current_image.path), p1)
    win._update_display()

    # Удаление не-текущего файла в режиме single_wing_mode = True (пересчет сводной статистики)
    win._load_file_paths([p1, p2])
    win.images[str(p1)].wings = [
     Wing(points=[WingPoint(x, y, True) for x, y in pts1], point_sources=["manual"] * 8)
    ]
    win.images[str(p2)].wings = [
     Wing(points=[WingPoint(x, y, True) for x, y in pts2], point_sources=["manual"] * 8)
    ]
    win.images[str(p1)].analyze_all_wings()
    win.images[str(p2)].analyze_all_wings()
    win._toggle_single_wing_mode(True)
    self.assertTrue(win.single_wing_mode)
    self.assertIsNotNone(win.analysis_widget.last_result)
    self.assertEqual(win.analysis_widget.last_result.total, 2)
    self.assertEqual(win.analysis_widget.analysis_table.item(0, 2).text(), "2")
    self.assertEqual(Path(win.current_image.path), p1)

    win.file_list.item(1).setCheckState(Qt.Checked)
    with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
     win._remove_files_action()

    self.assertEqual(win.file_list.count(), 1)
    self.assertEqual(Path(win.current_image.path), p1)
    self.assertIsNotNone(win.analysis_widget.last_result)
    self.assertEqual(win.analysis_widget.last_result.total, 1)
    self.assertEqual(win.analysis_widget.analysis_table.item(0, 2).text(), "1")
    self.assertTrue(p2.exists())
   finally:
    win.close()

 def test_delete_last_wing_persists_empty_tps_and_updates_left_list(self):
  """Удаление последнего крыла перезаписывает пустой .tps и обновляет маркер и статистику слева."""
  from unittest.mock import patch
  from PIL import Image
  from PyQt5.QtWidgets import QMessageBox
  from neurowings.ui.main_window import MainWindow
  from neurowings.core.project_io import save_project

  pts = [
   (116.0, 283.0), (181.0, 278.0), (143.0, 278.0), (124.0, 279.0),
   (142.0, 266.0), (150.0, 262.0), (155.0, 262.0), (140.0, 249.0),
  ]

  with tempfile.TemporaryDirectory() as t:
   img_p = Path(t) / "single.jpg"
   tps_p = img_p.with_suffix(".tps")
   Image.new("RGB", (300, 400), color=(240, 240, 240)).save(img_p)

   init_data = ImageData(
    img_p,
    wings=[Wing(points=[WingPoint(x, y) for x, y in pts])],
    width=300,
    height=400,
   )
   save_tps_from_image(init_data, tps_p)
   # Подтверждаем, что эта проба сохранена самой программой.
   save_project(init_data, tps_p)
   self.assertIn("LM=8", tps_p.read_text(encoding="cp1251"))

   with patch.object(MainWindow, "_load_models"), patch.object(MainWindow, "_load_gpt_config"):
    win = MainWindow()
   try:
    win._load_file_paths([img_p])
    self.assertEqual(len(win.current_image.wings), 1)
    self.assertTrue(win.file_list.item(0).text().startswith("✓"))
    self.assertEqual(win.lbl_files_stats.text(), "Готово: 1 из 1")

    win.wings_table.setCurrentCell(-1, -1)
    win.selected_wing_idx = 0
    with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes) as mock_q:
     win._delete_selected_wing()
     self.assertTrue(mock_q.called)

    self.assertEqual(len(win.current_image.wings), 0)
    self.assertFalse(win.current_image.is_modified)

    reloaded = ImageData(img_p, width=300, height=400)
    load_tps_into_image(reloaded, tps_p)
    self.assertEqual(len(reloaded.wings), 0)

    self.assertTrue(win.file_list.item(0).text().startswith("○"))
    self.assertEqual(win.lbl_files_stats.text(), "Готово: 0 из 1")
   finally:
    win.close()

 def test_rotate_ccw90_and_roundtrip_coordinates(self):
  """Поворот 90 влево и обратный поворот 90 вправо сохраняют размер, пиксельный маркер, точки и bbox 1:1."""
  from unittest.mock import patch
  from PIL import Image
  from neurowings.ui.main_window import MainWindow

  orig_pts = [
   (40.0, 95.0), (190.0, 88.0), (110.0, 86.0), (70.0, 89.0),
   (108.0, 62.0), (125.0, 52.0), (138.0, 54.0), (105.0, 28.0),
  ]
  orig_bbox = BBox(30.0, 20.0, 200.0, 105.0)

  with tempfile.TemporaryDirectory() as t:
   img_p = Path(t) / "rect_marker.png"
   im = Image.new("RGB", (240, 120), color=(240, 240, 240))
   for y in range(20):
    for x in range(20):
     im.putpixel((x, y), (255, 0, 0))
   im.save(img_p)

   with patch.object(MainWindow, "_load_models"), patch.object(MainWindow, "_load_gpt_config"):
    win = MainWindow()
   try:
    win._load_file_paths([img_p])
    win.current_image.wings = [
     Wing(
      points=[WingPoint(x, y, True) for x, y in orig_pts],
      bbox=BBox(orig_bbox.x1, orig_bbox.y1, orig_bbox.x2, orig_bbox.y2),
      point_sources=["manual"] * 8,
     )
    ]

    # Поворот 90 влево (ccw90): (240, 120) -> (120, 240), (x, y) -> (y, 239 - x), как в самом растре
    win._rotate_current_image_ccw()
    self.assertEqual((win.current_image.width, win.current_image.height), (120, 240))
    self.assertEqual(image_size(img_p), (120, 240))

    with Image.open(img_p) as rot_im:
     self.assertEqual(rot_im.getpixel((5, 234)), (255, 0, 0))
     self.assertEqual(rot_im.getpixel((5, 5)), (240, 240, 240))

    w_ccw = win.current_image.wings[0]
    for (ox, oy), pt in zip(orig_pts, w_ccw.points):
     self.assertAlmostEqual(pt.x, oy, places=6)
     self.assertAlmostEqual(pt.y, 239.0 - ox, places=6)
    self.assertAlmostEqual(w_ccw.bbox.x1, orig_bbox.y1, places=6)
    self.assertAlmostEqual(w_ccw.bbox.y1, 239.0 - orig_bbox.x2, places=6)
    self.assertAlmostEqual(w_ccw.bbox.x2, orig_bbox.y2, places=6)
    self.assertAlmostEqual(w_ccw.bbox.y2, 239.0 - orig_bbox.x1, places=6)

    # Обратный поворот 90 вправо (cw90): возврат 1:1 к (240, 120) и исходным координатам
    win._rotate_current_image_cw()
    self.assertEqual((win.current_image.width, win.current_image.height), (240, 120))
    self.assertEqual(image_size(img_p), (240, 120))

    with Image.open(img_p) as back_im:
     self.assertEqual(back_im.getpixel((5, 5)), (255, 0, 0))

    w_back = win.current_image.wings[0]
    for (ox, oy), pt in zip(orig_pts, w_back.points):
     self.assertAlmostEqual(pt.x, ox, places=6)
     self.assertAlmostEqual(pt.y, oy, places=6)
    self.assertAlmostEqual(w_back.bbox.x1, orig_bbox.x1, places=6)
    self.assertAlmostEqual(w_back.bbox.y1, orig_bbox.y1, places=6)
    self.assertAlmostEqual(w_back.bbox.x2, orig_bbox.x2, places=6)
    self.assertAlmostEqual(w_back.bbox.y2, orig_bbox.y2, places=6)
   finally:
    win.close()

 def test_image_split_auto_detect_and_crop_with_rotation_and_wings(self):
  """Авто-поиск 5 семей с синими этикетками, санитайзер имен и нарезка с поворотом ccw90, DPI и переносом крыльев."""
  import numpy as np
  from PIL import Image
  from neurowings.core.image_split import (
   detect_family_regions,
   sanitize_region_name,
   split_image_regions,
  )

  with tempfile.TemporaryDirectory() as t:
   scan_path = Path(t) / "multi_colony.jpg"
   arr = np.full((2200, 1200, 3), 255, dtype=np.uint8)

   y_starts = [70, 500, 930, 1360, 1790]
   for y0 in y_starts:
    # Синяя этикетка слева
    arr[y0 + 25 : y0 + 285, 35:195] = (110, 165, 248)
    # 2 ряда по 8 вертикальных крыльев (темное узкое основание сверху, широкая желто-коричневая вершина снизу)
    for row_y in (y0 + 15, y0 + 165):
     for col_idx in range(8):
      cx = 285 + col_idx * 110
      arr[row_y : row_y + 38, cx - 7 : cx + 7] = (85, 65, 40)
      arr[row_y + 38 : row_y + 125, cx - 20 : cx + 20] = (195, 155, 85)

   # 2 мелких артефакта в межсемейных зазорах
   arr[435:445, 580:590] = (140, 120, 100)
   arr[1295:1305, 720:730] = (140, 120, 100)

   Image.fromarray(arr, mode="RGB").save(scan_path, format="JPEG", quality=95, dpi=(1200, 1200))

   info = detect_family_regions(scan_path)
   regions = info["regions"]
   self.assertEqual(len(regions), 5)
   self.assertEqual(info["axis"], "horizontal")
   self.assertEqual(info["suggested_rotation"], "ccw90")
   for reg in regions:
    self.assertLessEqual(reg.x1, 50.0)
    self.assertGreaterEqual(reg.x2, 1150.0)

   # Проверка sanitize_region_name
   self.assertEqual(sanitize_region_name("№Б / тест: *?"), "№Б_тест")
   self.assertEqual(sanitize_region_name("CON"), "CON_1")
   self.assertEqual(sanitize_region_name("CON.txt"), "CON_1.txt")
   self.assertEqual(sanitize_region_name(""), "Семья")

   # Крыло внутри 1-й семьи для проверки переноса и пересчета координат в ccw90
   rx1, ry1, rx2, ry2 = regions[0].normalized(1200, 2200)
   cw, ch = rx2 - rx1, ry2 - ry1
   wing_pts = [
    (rx1 + 300.0, ry1 + 210.0), (rx1 + 520.0, ry1 + 195.0),
    (rx1 + 400.0, ry1 + 193.0), (rx1 + 335.0, ry1 + 196.0),
    (rx1 + 395.0, ry1 + 145.0), (rx1 + 425.0, ry1 + 125.0),
    (rx1 + 445.0, ry1 + 128.0), (rx1 + 385.0, ry1 + 85.0),
   ]
   wing_bbox = BBox(rx1 + 280.0, ry1 + 70.0, rx1 + 540.0, ry1 + 230.0)
   test_wing = Wing(
    points=[WingPoint(x, y, True) for x, y in wing_pts],
    bbox=wing_bbox,
    point_sources=["manual"] * 8,
   )

   created = split_image_regions(scan_path, regions[:2], rotation_mode="ccw90", wings=[test_wing])
   self.assertEqual(len(created), 2)
   for out_path, _ in created:
    self.assertTrue(out_path.exists())

   out0_path, out0_wings = created[0]
   out1_path, out1_wings = created[1]
   self.assertEqual(image_size(out0_path), (ch, cw))
   with Image.open(out0_path) as out0_im:
    out0_dpi = out0_im.info.get("dpi")
    self.assertIsNotNone(out0_dpi)
    self.assertAlmostEqual(float(out0_dpi[0]), 1200.0, delta=2.0)
    self.assertAlmostEqual(float(out0_dpi[1]), 1200.0, delta=2.0)

   self.assertEqual(len(out0_wings), 1)
   self.assertEqual(len(out1_wings), 0)
   tw = out0_wings[0]
   for (ox, oy), pt in zip(wing_pts, tw.points):
    self.assertAlmostEqual(pt.x, oy - ry1, places=5)
    self.assertAlmostEqual(pt.y, float(cw) - (ox - rx1), places=5)
   self.assertIsNotNone(tw.bbox)
   self.assertAlmostEqual(tw.bbox.x1, wing_bbox.y1 - ry1, places=5)
   self.assertAlmostEqual(tw.bbox.x2, wing_bbox.y2 - ry1, places=5)
   self.assertAlmostEqual(tw.bbox.y1, float(cw) - (wing_bbox.x2 - rx1), places=5)
   self.assertAlmostEqual(tw.bbox.y2, float(cw) - (wing_bbox.x1 - rx1), places=5)

   # Исходник сохранен, повторный запуск уникализирует имена с суффиксом _2
   self.assertTrue(scan_path.exists())
   self.assertEqual(image_size(scan_path), (1200, 2200))
   created_again = split_image_regions(scan_path, regions[:2], rotation_mode="ccw90")
   self.assertEqual(len(created_again), 2)
   self.assertNotEqual(created_again[0][0], out0_path)
   self.assertNotEqual(created_again[1][0], out1_path)
   self.assertTrue(created_again[0][0].stem.endswith("_2"))
   self.assertTrue(created_again[1][0].stem.endswith("_2"))

   # Досрочная остановка split_image_regions через should_stop возвращает [] и не создает файлов
   stop_dir = Path(t) / "stopped_out"
   stopped_created = split_image_regions(
    scan_path,
    regions[:2],
    rotation_mode="ccw90",
    output_dir=stop_dir,
    should_stop=lambda: True,
   )
   self.assertEqual(stopped_created, [])
   self.assertEqual(list(stop_dir.iterdir()) if stop_dir.exists() else [], [])

 def test_split_mode_gui_workflow_and_proxy_display(self):
  """Прокси-отображение read_pixmap_for_display и полный GUI-цикл режима Ножницы (EditMode.SPLIT)."""
  from unittest.mock import patch
  from PIL import Image
  from PyQt5.QtCore import Qt
  from neurowings.core.image_io import read_pixmap_for_display
  from neurowings.core.image_split import split_image_regions
  from neurowings.ui.main_window import MainWindow

  with tempfile.TemporaryDirectory() as t:
   img_p = Path(t) / "scan_gui.jpg"
   Image.new("RGB", (600, 400), color=(245, 245, 245)).save(img_p)

   # 1. Проверка прокси-режима read_pixmap_for_display
   pm, orig_w, orig_h, sx, sy = read_pixmap_for_display(
    img_p, max_display_side=200, megapixels_threshold=10000
   )
   self.assertFalse(pm.isNull())
   self.assertEqual((orig_w, orig_h), (600, 400))
   self.assertEqual(pm.width(), 200)
   self.assertAlmostEqual(pm.height(), 133, delta=1)
   self.assertAlmostEqual(sx, 3.0, delta=0.05)
   self.assertAlmostEqual(sy, 3.0, delta=0.05)

   # 2. GUI-сценарий режима EditMode.SPLIT в MainWindow
   with patch.object(MainWindow, "_load_models"), patch.object(MainWindow, "_load_gpt_config"):
    win = MainWindow()
   try:
    win._load_file_paths([img_p])
    win.show()
    app.processEvents()

    win._set_edit_mode(EditMode.SPLIT)
    app.processEvents()
    self.assertTrue(win.split_bar.isVisible())
    self.assertTrue(win.act_mode_split.isChecked())

    win.spin_split_count.setValue(3)
    win._apply_split_grid("horizontal")
    self.assertEqual(len(win.split_regions), 3)
    self.assertEqual(len(win.split_region_items), 3)
    self.assertTrue(win.btn_split_apply.isEnabled())

    win._on_split_region_delete(1)
    self.assertEqual(len(win.split_regions), 2)
    self.assertEqual(len(win.split_region_items), 2)

    win._on_split_region_created(10.0, 140.0, 590.0, 260.0)
    self.assertEqual(len(win.split_regions), 3)
    self.assertEqual(len(win.split_region_items), 3)

    # Помечаем исходник галочкой, чтобы убедиться, что _on_split_finished снимет ее
    win.file_list.item(0).setCheckState(Qt.Checked)
    created = split_image_regions(img_p, list(win.split_regions), rotation_mode="none")
    self.assertEqual(len(created), 3)

    win._on_split_finished(created)
    app.processEvents()

    self.assertEqual(win.file_list.count(), 4)
    self.assertEqual(Path(win.file_list.item(0).data(Qt.UserRole)), img_p)
    self.assertEqual(win.file_list.item(0).checkState(), Qt.Unchecked)

    created_paths = [p for p, _ in created]
    for i, expected_p in enumerate(created_paths, start=1):
     it = win.file_list.item(i)
     self.assertEqual(Path(it.data(Qt.UserRole)), expected_p)
     self.assertEqual(it.checkState(), Qt.Checked)

    self.assertEqual(win.edit_mode, EditMode.VIEW)
    self.assertFalse(win.act_mode_split.isChecked())
    self.assertFalse(win.split_bar.isVisible())
    self.assertIsNotNone(win.current_image)
    self.assertEqual(Path(win.current_image.path), created_paths[0])
   finally:
    win.close()

 def test_bbox_recognition_calibrated_and_processing_guards(self):
  """Калибровка точек в recognize_wing_in_bbox (point_sources='bbox'), гарды и сигналы SplitWorker."""
  from types import SimpleNamespace
  import numpy as np
  from PIL import Image
  from neurowings.core.constants import YOLO_TO_WINGSDIG
  from neurowings.core.image_split import generate_grid_regions
  from neurowings.workers.processing import ProcessingWorker
  from neurowings.workers.split import SplitWorker

  img_rgb = np.full((700, 1100, 3), 240, dtype=np.uint8)
  bbox = BBox(100.0, 100.0, 900.0, 600.0)
  wingsdig_pts = [
   (161.0, 538.0), (810.0, 489.0), (430.0, 487.0), (244.0, 491.0),
   (422.0, 368.0), (506.0, 323.0), (556.0, 328.0), (404.0, 197.0),
  ]
  yolo_global = [wingsdig_pts[YOLO_TO_WINGSDIG[i]] for i in range(8)]

  def fake_model_pose(crops_arg, **kwargs):
   crops = list(crops_arg) if isinstance(crops_arg, (list, tuple)) else [crops_arg]
   out = []
   for crop in crops:
    ch, cw = crop.shape[:2]
    margin_x = (cw - 800) / 2.0
    margin_y = (ch - 500) / 2.0
    x1m = 100.0 - margin_x
    y1m = 100.0 - margin_y
    local_xy = [[gx - x1m, gy - y1m] for gx, gy in yolo_global]
    kp = SimpleNamespace(
     xy=torch.tensor([local_xy], dtype=torch.float32),
     conf=torch.tensor([[0.95] * 8], dtype=torch.float32),
    )
    out.append(SimpleNamespace(keypoints=kp))
   return out

  wing = ProcessingWorker.recognize_wing_in_bbox(img_rgb, bbox, fake_model_pose, device="cpu")
  self.assertIsNotNone(wing)
  self.assertEqual(wing.point_sources, ["bbox"] * 8)

  expected_cal = ProcessingWorker._apply_kartashov_vein_axis_calibration(wingsdig_pts)
  expected_snapped = [(float(round(x)), float(round(y))) for x, y in expected_cal]
  self.assertEqual([(p.x, p.y) for p in wing.points], expected_snapped)
  self.assertEqual(wing.get_active_points(), [(p.x, p.y) for p in wing.points])
  self.assertNotEqual(wing.get_active_points(), [(p.x, p.y) for p in wing.points_yolo])
  self.assertIsNotNone(wing.analysis)
  self.assertTrue(wing.analysis.is_valid)

  # Гарды recognize_wing_in_bbox
  self.assertIsNone(ProcessingWorker.recognize_wing_in_bbox(img_rgb, bbox, model_pose=None))
  self.assertIsNone(
   ProcessingWorker.recognize_wing_in_bbox(np.zeros((0, 0, 3), dtype=np.uint8), bbox, fake_model_pose)
  )

  # Проверка сигналов progress и finished у SplitWorker (плюс stop-гард)
  with tempfile.TemporaryDirectory() as t:
   src = Path(t) / "worker_scan.jpg"
   Image.new("RGB", (200, 200), color=(230, 230, 230)).save(src)
   regs = generate_grid_regions(200, 200, 2, orientation="horizontal")

   progress_events = []
   finished_events = []
   error_events = []

   worker = SplitWorker(src, regs, rotation_mode="none")
   worker.progress.connect(lambda idx, total, msg: progress_events.append((idx, total, msg)))
   worker.finished.connect(lambda items: finished_events.append(items))
   worker.error.connect(lambda msg: error_events.append(msg))
   worker.run()

   self.assertEqual(error_events, [])
   self.assertEqual(len(progress_events), 2)
   self.assertEqual([(e[0], e[1]) for e in progress_events], [(1, 2), (2, 2)])
   self.assertEqual(len(finished_events), 1)
   self.assertEqual(len(finished_events[0]), 2)
   for out_p, _ in finished_events[0]:
    self.assertTrue(Path(out_p).exists())

   stopped_finished = []
   worker_stopped = SplitWorker(src, regs, rotation_mode="none")
   worker_stopped.finished.connect(lambda items: stopped_finished.append(items))
   worker_stopped.stop()
   worker_stopped.run()
   self.assertEqual(stopped_finished, [[]])

 # === НОВЫЕ ТЕСТЫ v2.4.0 ===

 def test_18_point_kartashov_score_and_batch_header(self):
  """Эталонная семья Карники (30 крыльев) набирает 18 из 18 баллов, а BatchResultsWidget показывает заголовок 'Баллы (из 18)'."""
  from neurowings.core.colony_analysis import analyze_colony
  from neurowings.ui.batch_widget import BatchResultsWidget
  from neurowings.ui.interpretation_widget import InterpretationWidget

  # 30 эталонных крыльев Carnica с минимальным разбросом и 100% соответствием породе
  wings = [
   self._make_analyzed_wing(
    round(2.82 + (i % 4) * 0.04, 4),
    round(3.40 + (i % 5) * 0.25, 4),
    round(1.050 + (i % 5) * 0.010, 4),
   )
   for i in range(30)
  ]
  summary = analyze_colony(wings, target_breed="Carnica", reanalyze_wings=False)
  self.assertEqual(summary.max_possible_score, 18)
  self.assertEqual(summary.total_score, 18)
  self.assertIn("(17-18 баллов)", summary.verdict_recommendation)

  interp = InterpretationWidget()
  interp.set_target_breed("Carnica")
  interp.update_data(wings)
  interp_text = interp.text_edit.toPlainText()
  self.assertIn("(17-18 баллов)", interp_text)
  self.assertIn("18 из 18", interp_text)

  batch_w = BatchResultsWidget()
  headers = [
   batch_w.batch_table.horizontalHeaderItem(c).text()
   for c in range(batch_w.batch_table.columnCount())
  ]
  self.assertIn("Баллы (из 18)", headers)
  self.assertEqual(headers[-1], "Баллы (из 18)")

 def test_version_rollback_semver_prefs_and_ui(self):
  """SemVer, откат версий, дедупликация бинарников, update prefs и вкладка обновлений в MainWindow."""
  import json
  from unittest.mock import patch, MagicMock
  from PyQt5.QtWidgets import QMessageBox
  from neurowings.ui.main_window import MainWindow
  from neurowings.core.update_manager import (
   parse_semver,
   compare_versions,
   classify_version_relation,
   normalize_update_info,
   fetch_available_releases,
   fetch_update_bundle,
   resolve_release_sha256,
   load_update_prefs,
   save_update_prefs,
  )

  # 1. parse_semver, compare_versions, classify_version_relation
  self.assertEqual(parse_semver("v2.4.0"), (2, 4, 0))
  self.assertEqual(parse_semver("2.0.4rc1"), (2, 0, 4))
  self.assertIsNone(parse_semver("2026-03-06"))
  self.assertIsNone(parse_semver("hotfix-onefile-2026-03-06"))

  self.assertEqual(compare_versions("2.0.4rc1", "2.0.4"), -1)
  self.assertEqual(compare_versions("2.4.0", "2.3.0"), 1)
  self.assertEqual(compare_versions("v2.4.0", "2.4.0"), 0)

  self.assertEqual(classify_version_relation("2.5.0", "2.4.0"), "upgrade")
  self.assertEqual(classify_version_relation("2.4.0", "2.4.0"), "same")
  self.assertEqual(classify_version_relation("2.3.0", "2.4.0"), "downgrade")

  # 2. normalize_update_info: извлечение версии из имени .exe при не-semver теге, пропуск draft и без .exe
  hotfix_payload = {
   "tag_name": "hotfix-onefile-2026-03-06",
   "name": "Hotfix onefile",
   "published_at": "2026-03-06T12:00:00Z",
   "assets": [
    {
     "name": "NeuroWings-2.0.4.exe",
     "size": 120_000_000,
     "browser_download_url": "https://github.com/fokper4-max/neurowings/releases/download/hotfix-onefile-2026-03-06/NeuroWings-2.0.4.exe",
    }
   ],
  }
  norm_hotfix = normalize_update_info(hotfix_payload)
  self.assertIsNotNone(norm_hotfix)
  self.assertEqual(norm_hotfix["version"], "2.0.4")
  self.assertEqual(norm_hotfix["tag_name"], "hotfix-onefile-2026-03-06")

  draft_payload = dict(hotfix_payload, draft=True)
  self.assertIsNone(normalize_update_info(draft_payload))

  models_only_payload = {
   "tag_name": "models-v1.0",
   "name": "Models pack",
   "assets": [
    {
     "name": "stage2_best.pth",
     "size": 45_000_000,
     "browser_download_url": "https://github.com/fokper4-max/neurowings/releases/download/models-v1.0/stage2_best.pth",
    }
   ],
  }
  self.assertIsNone(normalize_update_info(models_only_payload))

  # 3. fetch_available_releases, fetch_update_bundle, same_binary_as, fallback и resolve_release_sha256
  sha_240 = "a" * 64
  sha_222 = "b" * 64
  sha_230 = "c" * 64

  def _mk_gh_rel(tag, exe_name, pub, sha="", sha_asset_name=""):
   assets = [
    {
     "name": exe_name,
     "size": 140_000_000,
     "browser_download_url": f"https://github.com/fokper4-max/neurowings/releases/download/{tag}/{exe_name}",
    }
   ]
   if sha:
    assets[0]["digest"] = f"sha256:{sha}"
   if sha_asset_name:
    assets.append({
     "name": sha_asset_name,
     "size": 128,
     "browser_download_url": f"https://github.com/fokper4-max/neurowings/releases/download/{tag}/{sha_asset_name}",
    })
   return {
    "tag_name": tag,
    "name": f"Release {tag}",
    "published_at": pub,
    "assets": assets,
   }

  raw_list = [
   _mk_gh_rel("v2.2.0", "NeuroWings-2.2.0.exe", "2026-10-01T10:00:00Z", sha=sha_222),
   _mk_gh_rel("v2.4.0", "NeuroWings-2.4.0.exe", "2026-12-08T10:00:00Z", sha="", sha_asset_name="NeuroWings-2.4.0.exe.sha256"),
   _mk_gh_rel("v2.2.2", "NeuroWings-2.2.2.exe", "2026-10-10T10:00:00Z", sha=sha_222),
   _mk_gh_rel("v2.2.1", "NeuroWings-2.2.1.exe", "2026-10-05T10:00:00Z", sha=sha_222),
   _mk_gh_rel("v2.3.0", "NeuroWings-2.3.0.exe", "2026-11-20T10:00:00Z", sha=sha_230),
   models_only_payload,
   draft_payload,
  ]

  def fake_releases_urlopen(req, timeout=12, context=None):
   url = req.full_url if hasattr(req, "full_url") else str(req)
   resp = MagicMock()
   if url.endswith(".sha256"):
    resp.read.return_value = f"{sha_240}  NeuroWings-2.4.0.exe\n".encode("utf-8")
   else:
    resp.read.return_value = json.dumps(raw_list).encode("utf-8")
   resp.__enter__.return_value = resp
   resp.__exit__.return_value = False
   return resp

  with patch("neurowings.core.update_manager.urlopen", side_effect=fake_releases_urlopen):
   rels = fetch_available_releases()
   self.assertEqual([r["version"] for r in rels], ["2.4.0", "2.3.0", "2.2.2", "2.2.1", "2.2.0"])
   by_ver = {r["version"]: r for r in rels}
   self.assertEqual(by_ver["2.2.2"]["same_binary_as"], "")
   self.assertEqual(by_ver["2.2.1"]["same_binary_as"], "2.2.2")
   self.assertEqual(by_ver["2.2.0"]["same_binary_as"], "2.2.2")

   # resolve_release_sha256 подтягивает sha256 из доверенного .sha256 ассета
   resolved_240 = resolve_release_sha256(by_ver["2.4.0"])
   self.assertEqual(resolved_240["sha256"], sha_240)

   # fetch_update_bundle возвращает latest + отсортированный releases и резолвит sha256 у latest
   bundle = fetch_update_bundle("")
   self.assertEqual(bundle["source"], "github")
   self.assertEqual(bundle["latest"]["version"], "2.4.0")
   self.assertEqual(bundle["latest"]["sha256"], sha_240)
   self.assertEqual(len(bundle["releases"]), 5)

  # Fallback fetch_update_bundle -> fetch_update_feed при падении списка GitHub
  fb_feed = {
   "version": "2.4.0",
   "url": "https://193-124-117-175.nip.io/downloads/neurowings/NeuroWings-2.4.0.exe",
   "sha256": sha_240,
  }
  with patch("neurowings.core.update_manager.fetch_available_releases", side_effect=OSError("rate limit")), \
       patch("neurowings.core.update_manager.fetch_update_feed", return_value=normalize_update_info(fb_feed, source="feed")) as mock_fb:
   fb_bundle = fetch_update_bundle("")
   self.assertTrue(mock_fb.called)
   self.assertEqual(fb_bundle["latest"]["version"], "2.4.0")
   self.assertEqual(len(fb_bundle["releases"]), 1)

  # 4. load_update_prefs / save_update_prefs и MainWindow UI с изолированным Path.home
  from neurowings.core.constants import APP_VERSION
  base_maj, base_min, base_pat = parse_semver(APP_VERSION) or (2, 5, 0)
  future_ver = f"{base_maj}.{base_min + 1}.0"
  ignored_sample_ver = f"{base_maj}.{base_min}.{base_pat + 9}"
  self.assertEqual(classify_version_relation(future_ver, APP_VERSION), "upgrade")

  with tempfile.TemporaryDirectory() as home_tmp:
   with patch.object(Path, "home", return_value=Path(home_tmp)), patch("neurowings.ui.main_window.sys.platform", "win32"):
    self.assertEqual(load_update_prefs(), {})
    save_update_prefs({"ignored_version": ignored_sample_ver})
    self.assertEqual(load_update_prefs().get("ignored_version"), ignored_sample_ver)
    save_update_prefs({})
    self.assertEqual(load_update_prefs(), {})

    with patch.object(MainWindow, "_load_models"), patch.object(MainWindow, "_load_gpt_config"):
     win = MainWindow()
    try:
     rel_cur = {
      "version": APP_VERSION,
      "tag_name": f"v{APP_VERSION}",
      "download_url": f"https://github.com/fokper4-max/neurowings/releases/download/v{APP_VERSION}/NeuroWings-{APP_VERSION}.exe",
      "asset_size": 150_000_000,
      "published_at": "2026-12-08",
      "source": "github",
      "notes": [f"Текущая версия {APP_VERSION}"],
      "same_binary_as": "",
     }
     rel_230 = {
      "version": "2.3.0",
      "tag_name": "v2.3.0",
      "download_url": "https://github.com/fokper4-max/neurowings/releases/download/v2.3.0/NeuroWings-2.3.0.exe",
      "asset_size": 145_000_000,
      "published_at": "2026-11-20",
      "source": "github",
      "notes": ["Версия 2.3.0"],
      "same_binary_as": "",
     }
     rel_221 = {
      "version": "2.2.1",
      "tag_name": "v2.2.1",
      "download_url": "https://github.com/fokper4-max/neurowings/releases/download/v2.2.1/NeuroWings-2.2.1.exe",
      "asset_size": 140_000_000,
      "published_at": "2026-10-05",
      "source": "github",
      "notes": ["Версия 2.2.1"],
      "same_binary_as": "2.2.2",
     }
     rel_204 = {
      "version": "2.0.4",
      "tag_name": "hotfix-onefile-2026-03-06",
      "download_url": "https://github.com/fokper4-max/neurowings/releases/download/hotfix-onefile-2026-03-06/NeuroWings-2.0.4.exe",
      "asset_size": 120_000_000,
      "published_at": "2026-03-06",
      "source": "github",
      "notes": ["Старая сборка 2.0.4"],
      "same_binary_as": "",
     }

     check_info = dict(rel_cur)
     check_info["update_available"] = False
     check_info["available_releases"] = [rel_cur, rel_230, rel_221, rel_204]
     win._on_update_check_finished(check_info, manual=False)

     self.assertEqual(win.combo_update_versions.count(), 4)
     self.assertFalse(win.btn_install_update.isEnabled())

     # Выбор 2.3.0 -> текст кнопки содержит "Откат"
     win.combo_update_versions.setCurrentIndex(1)
     self.assertIn("Откат", win.btn_install_selected_version.text())
     self.assertTrue(win.btn_install_selected_version.isEnabled())

     # Выбор 2.2.1 -> подсказка про совпадение бинарника с 2.2.2
     win.combo_update_versions.setCurrentIndex(2)
     self.assertIn("2.2.2", win.lbl_selected_version_hint.text())

     # Выбор 2.0.4 -> предупреждение про версии ниже v2.2.0
     win.combo_update_versions.setCurrentIndex(3)
     self.assertIn("2.2.0", win.lbl_selected_version_hint.text())
     self.assertIn("Внимание", win.lbl_selected_version_hint.text())

     # Игнорирование будущей версии: auto-check (manual=False) не ставит 🔴, manual=True показывает обновление
     save_update_prefs({"ignored_version": future_ver})
     info_future = {
      "version": future_ver,
      "tag_name": f"v{future_ver}",
      "download_url": f"https://github.com/fokper4-max/neurowings/releases/download/v{future_ver}/NeuroWings-{future_ver}.exe",
      "asset_size": 155_000_000,
      "published_at": "2026-12-20",
      "source": "github",
      "notes": [f"Новая версия {future_ver}"],
      "same_binary_as": "",
      "update_available": True,
      "available_releases": [rel_cur],
     }
     tab_idx = win.tab_widget.indexOf(win.update_tab)
     win._on_update_check_finished(info_future, manual=False)
     self.assertEqual(win.tab_widget.tabText(tab_idx), "🔄 Обновление")
     self.assertNotIn("🔴", win.tab_widget.tabText(tab_idx))

     with patch.object(QMessageBox, "question", return_value=QMessageBox.No) as mock_q:
      win._on_update_check_finished(info_future, manual=True)
      self.assertTrue(mock_q.called)
     self.assertEqual(win.tab_widget.tabText(tab_idx), "🔄 Обновление 🔴")
     self.assertTrue(win.btn_install_update.isEnabled())
    finally:
     win.close()

 def test_windows_onefile_relaunch_env_and_script(self):
  """Очистка PyInstaller env, генерация PowerShell-скрипта перезапуска и ветки launch_windows_update_script."""
  from unittest.mock import patch
  from neurowings.core.update_manager import (
   _build_clean_windows_env,
   create_windows_update_script,
   launch_windows_update_script,
  )

  # 1. _build_clean_windows_env удаляет _PYI_*, _MEIPASS2 и _MEI* из PATH и выставляет PYINSTALLER_RESET_ENVIRONMENT=1
  dirty_env = {
   "_PYI_ARCHIVE_FILE": r"C:\Apps\NeuroWings.exe",
   "_PYI_APPLICATION_HOME_DIR": r"C:\Temp\_MEI12345",
   "_PYI_PARENT_PROCESS_LEVEL": "1",
   "_MEIPASS2": r"C:\Temp\_MEI12345",
   "PATH": r"C:\Temp\_MEI12345;C:\Windows",
   "SYSTEMROOT": r"C:\Windows",
  }
  with patch.dict(os.environ, dirty_env, clear=True):
   clean = _build_clean_windows_env()
  for forbidden_key in ("_PYI_ARCHIVE_FILE", "_PYI_APPLICATION_HOME_DIR", "_PYI_PARENT_PROCESS_LEVEL", "_MEIPASS2"):
   self.assertNotIn(forbidden_key, clean)
  self.assertFalse(any(k.upper().startswith("_PYI_") for k in clean))
  self.assertNotIn("_MEI12345", clean.get("PATH", ""))
  self.assertIn(r"C:\Windows", clean.get("PATH", ""))
  self.assertEqual(clean.get("SYSTEMROOT"), r"C:\Windows")
  self.assertEqual(clean.get("PYINSTALLER_RESET_ENVIRONMENT"), "1")

  # 2. create_windows_update_script с parent_pid_to_wait
  with tempfile.TemporaryDirectory() as t:
   src = Path(t) / "NeuroWings-2.4.0.exe"
   dst = Path(t) / "NeuroWings.exe"
   with patch("neurowings.core.update_manager.tempfile.gettempdir", return_value=t):
    ps1 = create_windows_update_script(src, dst, 11111, parent_pid_to_wait=22222)
   ps1_text = ps1.read_text(encoding="utf-8-sig")
   for token in (
    "updater.log",
    "_PYI_*",
    "PYINSTALLER_RESET_ENVIRONMENT",
    "Unblock-File",
    "-WorkingDirectory",
    "backedUp",
    "parentPidToWait = 22222",
    "for ($attempt = 1; $attempt -le 40; $attempt++)",
    "Start-Sleep -Milliseconds 1200",
   ):
    self.assertIn(token, ps1_text)

   # 3. launch_windows_update_script: без UAC и с UAC (путь с пробелами)
   spaced_dir = Path(t) / "dir with spaces"
   spaced_dir.mkdir(parents=True, exist_ok=True)
   spaced_script = spaced_dir / "apply update.ps1"
   spaced_script.write_text("# test", encoding="utf-8")

   with patch.dict(os.environ, dirty_env, clear=True), \
        patch("neurowings.core.update_manager.os.access", return_value=True), \
        patch("neurowings.core.update_manager.subprocess.Popen") as mock_popen, \
        patch("neurowings.core.update_manager.subprocess.run") as mock_run:
    launch_windows_update_script(spaced_script, dst)
    self.assertTrue(mock_popen.called)
    self.assertFalse(mock_run.called)
    popen_kwargs = mock_popen.call_args.kwargs
    passed_env = popen_kwargs.get("env", {})
    self.assertEqual(passed_env.get("PYINSTALLER_RESET_ENVIRONMENT"), "1")
    self.assertNotIn("_PYI_ARCHIVE_FILE", passed_env)
    creationflags = int(popen_kwargs.get("creationflags", 0))
    self.assertEqual(creationflags & 0x00000008, 0)

   with patch("neurowings.core.update_manager.os.access", return_value=False), \
        patch("neurowings.core.update_manager.subprocess.Popen") as mock_popen, \
        patch("neurowings.core.update_manager.subprocess.run") as mock_run:
    launch_windows_update_script(spaced_script, dst)
    self.assertFalse(mock_popen.called)
    self.assertTrue(mock_run.called)
    run_cmd = mock_run.call_args.args[0]
    cmd_str = " ".join(str(part) for part in run_cmd)
    # Временный каталог Windows может включать русское имя пользователя.
    # Проверяем точный путь и для прямой, и для кодированной команды.
    import base64, re
    if re.fullmatch(r"[A-Za-z0-9 _.~/:\\-]+", str(spaced_script)):
     self.assertIn(f'-File "{spaced_script}"', cmd_str)
    else:
     match = re.search(r"-EncodedCommand ([a-zA-Z0-9+/=]+)", cmd_str)
     self.assertIsNotNone(match)
     decoded = base64.b64decode(match.group(1), validate=True).decode("utf-16-le")
     path_match = re.search(r"FromBase64String\('([^']+)'\)", decoded)
     self.assertIsNotNone(path_match)
     self.assertEqual(base64.b64decode(path_match.group(1), validate=True).decode("utf-8"), str(spaced_script))

 def test_temp_add_point_context_menu_and_delete(self):
  """Временные точки режима ADD (temp_add): zValue=210, удаление по индексу, отмена и приоритет _find_context_target."""
  from unittest.mock import patch
  from PIL import Image
  from PyQt5.QtWidgets import QGraphicsScene
  from neurowings.ui.graphics_items import PointItem
  from neurowings.ui.graphics_view import ZoomableGraphicsView
  from neurowings.ui.main_window import MainWindow

  pts = [
   (40.0, 220.0), (260.0, 220.0), (140.0, 200.0), (90.0, 200.0),
   (130.0, 150.0), (170.0, 130.0), (185.0, 138.0), (130.0, 80.0),
  ]

  with tempfile.TemporaryDirectory() as t:
   img_p = Path(t) / "wing_add.jpg"
   Image.new("RGB", (400, 300), color=(240, 240, 240)).save(img_p)

   with patch.object(MainWindow, "_load_models"), patch.object(MainWindow, "_load_gpt_config"):
    win = MainWindow()
   try:
    win._load_file_paths([img_p])
    w0 = Wing(points=[WingPoint(x, y, True) for x, y in pts], point_sources=["manual"] * 8)
    win.current_image.wings = [w0]
    win.current_image.analyze_all_wings()
    win._update_display()

    win._set_edit_mode(EditMode.ADD)
    win._on_scene_clicked(60.0, 70.0)
    win._on_scene_clicked(95.0, 85.0)

    self.assertEqual(len(win.adding_points), 2)
    self.assertEqual(len(win.temp_add_items), 2)
    for idx, item in enumerate(win.temp_add_items):
     self.assertEqual(item.source_type, "temp_add")
     self.assertEqual(item.zValue(), 210)
     self.assertEqual(item.point_idx, idx)
     self.assertEqual(item.label.text(), str(idx + 1))

    # Удаляем 1-ю временную точку -> остается 1 точка с point_idx == 0 и подписью "1"
    win._on_point_delete(1, 0)
    self.assertEqual(len(win.adding_points), 1)
    self.assertEqual(len(win.temp_add_items), 1)
    self.assertEqual(win.temp_add_items[0].point_idx, 0)
    self.assertEqual(win.temp_add_items[0].label.text(), "1")
    self.assertEqual(win.adding_points[0], (95.0, 85.0))

    # Отмена добавления нового крыла через point_idx == -1
    win._on_point_delete(1, -1)
    self.assertEqual(len(win.adding_points), 0)
    self.assertEqual(len(win.temp_add_items), 0)
   finally:
    win.close()

  # Приоритет ZoomableGraphicsView._find_context_target: temp_add важнее обычной точки в тех же координатах
  scene = QGraphicsScene(0, 0, 400, 400)
  view = ZoomableGraphicsView(scene)
  view.resize(400, 400)
  view.show()
  app.processEvents()
  try:
   normal_pt = PointItem(200.0, 200.0, global_idx=0, wing_idx=0, point_idx=0, radius=2.0, source_type="active")
   temp_pt = PointItem(200.0, 200.0, global_idx=8, wing_idx=1, point_idx=0, radius=2.0, source_type="temp_add")
   scene.addItem(normal_pt)
   scene.addItem(temp_pt)
   app.processEvents()

   vp_pos = view.mapFromScene(200.0, 200.0)
   self.assertIs(view._find_context_target(vp_pos), temp_pt)

   # Даже если обычную точку поднять по Z выше, приоритет остается за temp_add
   normal_pt.setZValue(300)
   self.assertIs(view._find_context_target(vp_pos), temp_pt)
  finally:
   view.close()

 def test_tiled_display_and_split_21px_filter_and_delete_key(self):
  """Тайловый рендер read_display_tiles (нативный и прокси), фильтр 21px полоски, _is_single_wing_grid_split и Delete в SPLIT."""
  import numpy as np
  from PIL import Image
  from PyQt5.QtCore import Qt, QEvent
  from PyQt5.QtGui import QKeyEvent
  from PyQt5.QtWidgets import QGraphicsScene
  from neurowings.core.image_io import read_display_tiles, clear_image_cache
  from neurowings.core.image_split import SplitRegion, split_image_regions, _is_single_wing_grid_split
  from neurowings.ui.graphics_items import SplitRegionItem
  from neurowings.ui.graphics_view import ZoomableGraphicsView

  with tempfile.TemporaryDirectory() as t:
   strip_p = Path(t) / "tall_strip.png"
   Image.new("RGB", (400, 9000), color=(240, 240, 240)).save(strip_p)
   clear_image_cache()

   # 1. Нативный тайловый рендер 400 x 9000 -> 3 тайла без масштабирования
   tiles, orig_w, orig_h, sx, sy = read_display_tiles(strip_p)
   self.assertEqual((orig_w, orig_h), (400, 9000))
   self.assertEqual(sx, 1.0)
   self.assertEqual(sy, 1.0)
   self.assertEqual(len(tiles), 3)
   self.assertEqual([(x, y) for x, y, _ in tiles], [(0.0, 0.0), (0.0, 4096.0), (0.0, 8192.0)])
   for _, _, pm in tiles:
    self.assertFalse(pm.isNull())

   # 2. Прокси-ветка read_display_tiles с ограничением пикселей
   proxy_tiles, p_w, p_h, psx, psy = read_display_tiles(
    strip_p, native_max_pixels=1_000_000, proxy_target_pixels=500_000
   )
   self.assertEqual((p_w, p_h), (400, 9000))
   self.assertGreater(psx, 1.0)
   self.assertGreater(psy, 1.0)
   decoded_area = sum(pm.width() * pm.height() for _, _, pm in proxy_tiles)
   self.assertLessEqual(decoded_area, 600_000)

   # 3. split_image_regions отбрасывает вырожденную полоску 21px и сохраняет нормальный регион
   out_dir = Path(t) / "split_out"
   created = split_image_regions(
    strip_p,
    [
     SplitRegion(0, 0, 21, 9000, name="thin_strip"),
     SplitRegion(0, 0, 400, 3000, name="good_colony"),
    ],
    rotation_mode="none",
    output_dir=out_dir,
   )
   self.assertEqual(len(created), 1)
   out_path, _ = created[0]
   self.assertIn("good_colony", out_path.name)
   self.assertEqual(image_size(out_path), (400, 3000))

  # 4. _is_single_wing_grid_split отклоняет 3 столбца одной семьи и пропускает 5 семей с широкими зазорами
  dummy_mask = np.ones((10, 10), dtype=bool)
  cols_wings = [(10, 10, 80, 190, 12000, dummy_mask) for _ in range(15)]
  three_cols_bands = [(40, 130), (155, 245), (270, 360)]
  self.assertTrue(_is_single_wing_grid_split(three_cols_bands, cols_wings, "x"))

  five_fam_wings = [(10, 10, 45, 110, 4000, dummy_mask) for _ in range(25)]
  five_fam_bands = [(70, 370), (500, 800), (930, 1230), (1360, 1660), (1790, 2090)]
  self.assertFalse(_is_single_wing_grid_split(five_fam_bands, five_fam_wings, "y"))

  # 5. Клавиша Qt.Key_Delete в EditMode.SPLIT на выделенной SplitRegionItem испускает split_region_delete_requested
  scene = QGraphicsScene(0, 0, 600, 400)
  view = ZoomableGraphicsView(scene)
  view.resize(600, 400)
  view.set_edit_mode(EditMode.SPLIT)
  r0 = SplitRegionItem(10, 10, 280, 180, region_idx=0, name="Семья_1")
  r1 = SplitRegionItem(10, 200, 280, 380, region_idx=1, name="Семья_2")
  scene.addItem(r0)
  scene.addItem(r1)
  r1.setSelected(True)

  deleted_indices = []
  view.split_region_delete_requested.connect(lambda idx: deleted_indices.append(idx))
  view.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_Delete, Qt.NoModifier))
  self.assertEqual(deleted_indices, [1])
  view.close()

 def test_merged_multi_scan_colony_checked_subset_and_exports(self):
  """Объединение отмеченных файлов в 1 семью, переход по клику к исходному файлу, пересчет при снятии галочки, Excel, PDF и smoke-export."""
  import contextlib
  import io
  from unittest.mock import patch
  import openpyxl
  from PIL import Image
  from PyQt5.QtCore import Qt
  from neurowings.batch_cli import run_smoke_export
  from neurowings.core.pdf_passport import generate_pdf_passport
  from neurowings.ui.main_window import MainWindow

  # Реальная геометрия крыла Carnica (CI~2.63, DsA~+4.09, HI~1.126), валидная при wing.analyze()
  carnica_pts = [
   (40.0, 220.0), (260.0, 220.0), (140.0, 200.0), (90.0, 200.0),
   (130.0, 150.0), (170.0, 130.0), (185.0, 138.0), (130.0, 80.0),
  ]

  def _make_five_carnica_wings():
   out = []
   for k in range(5):
    shift = float(k * 2)
    w = Wing(
     points=[WingPoint(x + shift, y, True) for x, y in carnica_pts],
     point_sources=["manual"] * 8,
     is_enabled=True,
    )
    w.analyze(image_height=300, image_width=400)
    self.assertTrue(w.analysis.is_valid)
    self.assertIn("Carnica", w.analysis.breeds)
    out.append(w)
   return out

  with tempfile.TemporaryDirectory() as t:
   paths = []
   for idx in range(1, 5):
    p = Path(t) / f"colony8_scan{idx}.jpg"
    Image.new("RGB", (400, 300), color=(240, 240, 240)).save(p)
    paths.append(p)

   with patch.object(MainWindow, "_load_models"), patch.object(MainWindow, "_load_gpt_config"):
    win = MainWindow()
   try:
    win._load_file_paths(paths)
    for p in paths:
     win.images[str(p)].wings = _make_five_carnica_wings()
     win.images[str(p)].analyze_all_wings()

    # Отмечаем галочками только первые 3 файла (15 крыльев)
    for row in range(3):
     win.file_list.item(row).setCheckState(Qt.Checked)
    win.file_list.item(3).setCheckState(Qt.Unchecked)

    win._toggle_single_wing_mode(True)
    app.processEvents()

    self.assertIsNotNone(win.analysis_widget.last_result)
    self.assertEqual(win.analysis_widget.last_result.total, 15)
    self.assertEqual(win.analysis_widget.results_table.rowCount(), 15)
    self.assertEqual(win.analysis_widget.results_table.columnCount(), 8)
    self.assertEqual(win.analysis_widget.results_table.horizontalHeaderItem(7).text(), "Источник")
    self.assertTrue(win.batch_widget.batch_table.item(0, 0).text().startswith("🔗 ИТОГО:"))

    # Клик по строке #11 (0-based row=10 -> 1-е крыло 3-го файла) испускает goto_source_wing_signal и переключает MainWindow
    self.assertEqual(Path(win.current_image.path), paths[0])
    goto_events = []
    win.analysis_widget.goto_source_wing_signal.connect(lambda p_str, w_idx: goto_events.append((p_str, w_idx)))
    self.assertEqual(win.analysis_widget.results_table.item(10, 0).text(), "11")
    win.analysis_widget.results_table.cellClicked.emit(10, 0)
    app.processEvents()

    self.assertEqual(len(goto_events), 1)
    self.assertEqual(Path(goto_events[0][0]), paths[2])
    self.assertEqual(goto_events[0][1], 0)
    self.assertEqual(Path(win.current_image.path), paths[2])
    self.assertEqual(win.file_list.currentRow(), 2)

    # Снятие галочки с 1 файла пересчитывает total == 10
    win.file_list.item(2).setCheckState(Qt.Unchecked)
    app.processEvents()
    self.assertEqual(win.analysis_widget.last_result.total, 10)
    self.assertEqual(win.analysis_widget.results_table.rowCount(), 10)

    # Экспорт Excel: лист "Крылья" с 10 строками (11 с заголовком) и 8 колонками
    xlsx_path = Path(t) / "merged_colony.xlsx"
    win.analysis_widget._do_export(xlsx_path)
    self.assertTrue(xlsx_path.exists())
    wb = openpyxl.load_workbook(xlsx_path)
    try:
     self.assertIn("Крылья", wb.sheetnames)
     ws_wings = wb["Крылья"]
     self.assertEqual(ws_wings.max_row, 11)
     self.assertEqual(ws_wings.max_column, 8)
     self.assertEqual(ws_wings.cell(1, 8).value, "Источник")
    finally:
     wb.close()

    # Генерация PDF-паспорта с subtitle
    pdf_path = Path(t) / "merged_passport.pdf"
    merged_wings = list(win.analysis_widget.current_data)
    out_pdf = generate_pdf_passport(
     merged_wings,
     pdf_path,
     sample_name="Семья 8 (объединенная)",
     target_breed="Carnica",
     subtitle=f"Объединено 2 файла: {paths[0].name}, {paths[1].name}",
    )
    self.assertTrue(out_pdf.exists())
    self.assertEqual(out_pdf.read_bytes()[:5], b"%PDF-")
    self.assertGreater(out_pdf.stat().st_size, 5000)

    # Smoke-экспорт (PDF + XLSX)
    smoke_dir = Path(t) / "smoke_export"
    stdout_buf = io.StringIO()
    with contextlib.redirect_stdout(stdout_buf):
     exit_code = run_smoke_export(str(smoke_dir))
    self.assertEqual(exit_code, 0)
    smoke_pdf = smoke_dir / "smoke_passport.pdf"
    smoke_xlsx = smoke_dir / "smoke_analysis.xlsx"
    self.assertTrue(smoke_pdf.exists())
    self.assertEqual(smoke_pdf.read_bytes()[:5], b"%PDF-")
    self.assertGreater(smoke_pdf.stat().st_size, 5000)
    self.assertTrue(smoke_xlsx.exists())
    wb_smoke = openpyxl.load_workbook(smoke_xlsx)
    try:
     self.assertIn("Анализ", wb_smoke.sheetnames)
     self.assertEqual(wb_smoke["Анализ"]["B1"].value, 18)
    finally:
     wb_smoke.close()
   finally:
    win.close()

 def test_detection_voronoi_reinhard_and_ray_snap_guards(self):
  """Равномерные тайлы _make_even_spans, Reinhard-нормализация _normalize_crop_for_stage2 и гарды _snap_vein_ray_intersection."""
  import math
  import cv2
  import numpy as np
  from neurowings.workers.processing import ProcessingWorker

  # 1. _make_even_spans(9136, 3800, 900) -> 3 равных интервала с перекрытием >= 900 и покрытием 0..9136
  spans, actual_ov = ProcessingWorker._make_even_spans(9136, 3800, 900)
  self.assertEqual(len(spans), 3)
  self.assertEqual(spans[0][0], 0)
  self.assertEqual(spans[-1][1], 9136)
  self.assertGreaterEqual(actual_ov, 900.0)
  for s, e in spans:
   self.assertEqual(e - s, 3800)
  for i in range(len(spans) - 1):
   self.assertGreaterEqual(spans[i][1] - spans[i + 1][0], 900)

  # 2. _normalize_crop_for_stage2: теплый кроп без изменений, холодный нормализуется (растет R - B)
  warm_crop = np.empty((64, 64, 3), dtype=np.uint8)
  warm_crop[:, :, 0] = 140  # B
  warm_crop[:, :, 1] = 190  # G
  warm_crop[:, :, 2] = 205  # R
  out_warm = ProcessingWorker._normalize_crop_for_stage2(warm_crop)
  self.assertTrue(np.array_equal(out_warm, warm_crop))

  cold_crop = np.empty((64, 64, 3), dtype=np.uint8)
  cold_crop[:, :, 0] = 195  # B
  cold_crop[:, :, 1] = 195  # G
  cold_crop[:, :, 2] = 198  # R
  out_cold = ProcessingWorker._normalize_crop_for_stage2(cold_crop)
  rb_before = float(cold_crop[:, :, 2].mean()) - float(cold_crop[:, :, 0].mean())
  rb_after = float(out_cold[:, :, 2].mean()) - float(out_cold[:, :, 0].mean())
  self.assertGreater(rb_after, rb_before + 20.0)

  # 3. _snap_vein_ray_intersection: черный, белый, краевой кроп и синтетическая Y-развилка в пределах max_shift
  max_shift = 7.0
  black_crop = np.zeros((100, 100, 3), dtype=np.uint8)
  white_crop = np.full((100, 100, 3), 255, dtype=np.uint8)

  for crop, (px, py) in [
   (black_crop, (50.0, 50.0)),
   (white_crop, (50.0, 50.0)),
   (white_crop, (4.0, 4.0)),
   (white_crop, (96.0, 96.0)),
  ]:
   nx, ny = ProcessingWorker._snap_vein_ray_intersection(crop, px, py, max_shift=max_shift)
   self.assertTrue(math.isfinite(nx) and math.isfinite(ny))
   self.assertLessEqual(math.hypot(nx - px, ny - py), max_shift + 1e-6)

  # Контрастная Y-развилка (3 темных луча из центра (53, 52))
  fork_crop = np.full((120, 120, 3), 235, dtype=np.uint8)
  cx, cy = 53, 52
  for ang_deg in (20, 150, 275):
   rad = math.radians(ang_deg)
   ex = int(round(cx + 35 * math.cos(rad)))
   ey = int(round(cy + 35 * math.sin(rad)))
   cv2.line(fork_crop, (cx, cy), (ex, ey), (30, 30, 30), thickness=3)
  sx, sy = ProcessingWorker._snap_vein_ray_intersection(fork_crop, 50.0, 50.0, max_shift=max_shift)
  self.assertTrue(math.isfinite(sx) and math.isfinite(sy))
  self.assertLessEqual(math.hypot(sx - 50.0, sy - 50.0), max_shift + 1e-6)

 # === НОВЫЕ ТЕСТЫ v2.5.0 ===

 def _make_geometric_wing(self, target_ci: float, target_dsa: float, target_hi: float, enabled: bool = True) -> Wing:
  """Собрать 8-точечное крыло с точной геометрией, дающей заданные CI, DsA и HI при wing.analyze()."""
  import math
  dx_p8 = -300.0 * math.tan(math.radians(target_dsa))
  l57 = 100.0 * target_hi
  t_ci = target_ci / (1.0 + target_ci)
  pts = [
   WingPoint(100.0, 200.0),
   WingPoint(700.0, 200.0),
   WingPoint(400.0, 300.0),
   WingPoint(300.0, 300.0),
   WingPoint(250.0, 420.0),
   WingPoint(250.0 + l57 * t_ci, 420.0),
   WingPoint(250.0 + l57, 420.0),
   WingPoint(400.0 + dx_p8, 500.0),
  ]
  w = Wing(points=pts, point_sources=["manual"] * 8, is_enabled=enabled)
  w.analyze()
  return w

 def test_aek_import_export_roundtrip_and_negative_y(self):
  """Нативный .aek (CP1251/CRLF, y>0), TPS->.aek (UTF-8, y<0), точный расчёт без round(), roundtrip и MainWindow.import_aek_file."""
  from unittest.mock import patch
  from PIL import Image
  from PyQt5.QtWidgets import QGraphicsTextItem
  from neurowings.core.aek_io import parse_aek_file, load_aek_into_image, save_aek_from_image
  from neurowings.ui.main_window import MainWindow

  # Дробные субпиксельные координаты (<= 5 значащих цифр, чтобы %.6g сохранял 1:1)
  wing1_pos = [
   (40.37, 220.64), (260.82, 220.19), (140.45, 200.73), (90.28, 200.61),
   (130.91, 150.42), (170.34, 130.87), (185.69, 138.14), (130.53, 80.26),
  ]
  wing2_pos = [
   (65.18, 245.77), (285.63, 245.32), (165.29, 225.81), (115.14, 225.49),
   (155.72, 175.36), (195.21, 155.93), (210.48, 163.27), (155.39, 105.12),
  ]
  img_h = 300
  wing1_neg = [(x, round(y - img_h, 2)) for x, y in wing1_pos]
  wing2_neg = [(x, round(y - img_h, 2)) for x, y in wing2_pos]

  exp1 = calculate_indices([(x, -y) for x, y in wing1_pos])
  exp2 = calculate_indices([(x, -y) for x, y in wing2_pos])
  exp1_rounded = calculate_indices([(round(x), -round(y)) for x, y in wing1_pos])
  # Убеждаемся, что субпиксельные и округлённые индексы действительно различаются
  self.assertGreater(abs(exp1["CI"] - exp1_rounded["CI"]), 1e-3)

  def _build_aek_text(l1: str, dpi: int, wings_pts, newline: str) -> str:
   lines = [l1, str(dpi), "1800", "1280", "8", "0", "0", "0"]
   for wpts in wings_pts:
    for x, y in wpts:
     lines.append(f"{x:g} {y:g}")
   return newline.join(lines) + newline

  with tempfile.TemporaryDirectory() as t:
   tmp = Path(t)
   # 1. Парсинг нативного .aek (y > 0, CP1251, CRLF) и .aek из TPS (y < 0, UTF-8)
   aek_pos = tmp / "native_cp1251.aek"
   l1_cp1251 = r"C:\Пасека\Карника_семья1.jpg"
   aek_pos.write_bytes(_build_aek_text(l1_cp1251, 600, [wing1_pos, wing2_pos], "\r\n").encode("cp1251"))

   aek_neg = tmp / "from_tps_utf8.aek"
   l1_utf8 = "/несуществующий/путь/Проба_TPS.jpg"
   aek_neg.write_bytes(_build_aek_text(l1_utf8, 300, [wing1_neg, wing2_neg], "\n").encode("utf-8"))

   parsed_pos = parse_aek_file(aek_pos)
   self.assertEqual(parsed_pos["image_path"], l1_cp1251)
   self.assertEqual(parsed_pos["dpi"], 600)
   self.assertFalse(parsed_pos["has_negative_y"])
   self.assertEqual(len(parsed_pos["wings_raw"]), 2)

   parsed_neg = parse_aek_file(aek_neg)
   self.assertEqual(parsed_neg["image_path"], l1_utf8)
   self.assertEqual(parsed_neg["dpi"], 300)
   self.assertTrue(parsed_neg["has_negative_y"])
   self.assertEqual(len(parsed_neg["wings_raw"]), 2)

   # 2. load_aek_into_image без картинки (height=0) и с картинкой (height > 0): точные CI, DsA, HI без round()
   img_no_pic_pos = ImageData(path=aek_pos, width=0, height=0)
   self.assertEqual(load_aek_into_image(aek_pos, img_no_pic_pos), 2)
   self.assertTrue(img_no_pic_pos.is_processed)
   for w, exp in zip(img_no_pic_pos.wings, (exp1, exp2)):
    self.assertTrue(w.analysis.is_valid)
    self.assertAlmostEqual(w.analysis.CI, exp["CI"], places=4)
    self.assertAlmostEqual(w.analysis.DsA, exp["DsA"], places=4)
    self.assertAlmostEqual(w.analysis.HI, exp["HI"], places=4)

   img_no_pic_neg = ImageData(path=aek_neg, width=0, height=0)
   self.assertEqual(load_aek_into_image(aek_neg, img_no_pic_neg), 2)
   self.assertGreater(min(p.y for w in img_no_pic_neg.wings for p in w.points), 0.0)
   for w, exp in zip(img_no_pic_neg.wings, (exp1, exp2)):
    self.assertTrue(w.analysis.is_valid)
    self.assertAlmostEqual(w.analysis.CI, exp["CI"], places=4)
    self.assertAlmostEqual(w.analysis.DsA, exp["DsA"], places=4)
    self.assertAlmostEqual(w.analysis.HI, exp["HI"], places=4)

   scan_path = tmp / "real_scan.jpg"
   Image.new("RGB", (400, img_h), color=(245, 245, 245)).save(scan_path)
   img_with_pic = ImageData(path=scan_path, width=400, height=img_h)
   self.assertEqual(load_aek_into_image(aek_neg, img_with_pic), 2)
   self.assertAlmostEqual(img_with_pic.wings[0].points[0].y, wing1_pos[0][1], places=4)
   self.assertAlmostEqual(img_with_pic.wings[0].analysis.CI, exp1["CI"], places=4)
   self.assertAlmostEqual(img_with_pic.wings[0].analysis.DsA, exp1["DsA"], places=4)
   self.assertAlmostEqual(img_with_pic.wings[0].analysis.HI, exp1["HI"], places=4)

   # 3. save_aek_from_image -> load_aek_into_image roundtrip (0.0001 точность, пропуск disabled и NaN, CRLF)
   disabled_wing = Wing(points=[WingPoint(x + 10.0, y + 10.0) for x, y in wing1_pos], is_enabled=False)
   nan_wing = Wing(
    points=[WingPoint(float("nan"), 100.0)] + [WingPoint(x, y) for x, y in wing1_pos[1:]],
    is_enabled=True,
   )
   img_export = ImageData(
    path=scan_path,
    wings=[img_no_pic_pos.wings[0], disabled_wing, nan_wing, img_no_pic_pos.wings[1]],
    width=400,
    height=img_h,
   )
   rt_aek = save_aek_from_image(img_export, tmp / "roundtrip.aek")
   raw_bytes = rt_aek.read_bytes()
   self.assertIn(b"\r\n", raw_bytes)
   self.assertEqual(raw_bytes.replace(b"\r\n", b"").count(b"\n"), 0)

   img_reloaded = ImageData(path=rt_aek, width=0, height=0)
   self.assertEqual(load_aek_into_image(rt_aek, img_reloaded), 2)
   for w, exp, orig_pts in zip(img_reloaded.wings, (exp1, exp2), (wing1_pos, wing2_pos)):
    self.assertAlmostEqual(w.analysis.CI, exp["CI"], places=4)
    self.assertAlmostEqual(w.analysis.DsA, exp["DsA"], places=4)
    self.assertAlmostEqual(w.analysis.HI, exp["HI"], places=4)
    for pt, (ox, oy) in zip(w.points, orig_pts):
     self.assertAlmostEqual(pt.x, ox, places=4)
     self.assertAlmostEqual(pt.y, oy, places=4)

   # 4. Интеграция в MainWindow.import_aek_file без изображения
   with patch.object(MainWindow, "_load_models"), patch.object(MainWindow, "_load_gpt_config"):
    win = MainWindow()
   try:
    ok = win.import_aek_file(aek_pos, interactive=False)
    self.assertTrue(ok)
    self.assertEqual(win.file_list.count(), 1)
    list_text = win.file_list.item(0).text()
    self.assertIn("✓", list_text)
    self.assertIn(aek_pos.name, list_text)
    self.assertIsNotNone(win.current_image)
    self.assertEqual(len(win.current_image.wings), 2)
    self.assertAlmostEqual(win.current_image.wings[0].analysis.CI, exp1["CI"], places=4)
    self.assertAlmostEqual(win.current_image.wings[0].analysis.DsA, exp1["DsA"], places=4)
    self.assertAlmostEqual(win.current_image.wings[0].analysis.HI, exp1["HI"], places=4)
    # Проверяем, что AnalysisWidget и BatchResultsWidget не переворачивают знак DsA при reanalyze
    win._update_analysis_widget()
    win._update_batch_widget()
    self.assertIsNotNone(win.analysis_widget.last_result)
    self.assertAlmostEqual(win.analysis_widget.last_result.dsa.mean, (exp1["DsA"] + exp2["DsA"]) / 2.0, places=3)
    self.assertAlmostEqual(win.current_image.wings[0].analysis.DsA, exp1["DsA"], places=4)

    # _load_current_image не падает и показывает подсказку на холсте (QGraphicsTextItem)
    win._load_current_image()
    app.processEvents()
    text_items = [it for it in win.scene.items() if isinstance(it, QGraphicsTextItem)]
    self.assertGreaterEqual(len(text_items), 1)
    combined_hint = " ".join(it.toPlainText() for it in text_items)
    self.assertIn(".aek", combined_hint)
    self.assertIn("без изображения скана", combined_hint)
    self.assertIsNotNone(win.analysis_widget.last_result)
    self.assertEqual(win.analysis_widget.last_result.total, 2)
   finally:
    win.close()

 def test_graphs_widget_poroda_pchel_style_and_png_export(self):
  """4 стиля графиков GraphsWidget, режим «Порода пчел» с круговыми диаграммами и экспорт PNG (200 DPI)."""
  from PIL import Image
  from neurowings.ui.graphs_widget import GraphsWidget

  gw = GraphsWidget()
  try:
   self.assertEqual(gw.combo_chart_style.count(), 4)
   self.assertEqual(gw.combo_chart_style.currentIndex(), 2)
   self.assertTrue(gw.graph_pies.isHidden())

   ci_vals = [2.45, 2.52, 2.60, 2.58, 2.65, 2.71, 2.48, 2.55, 2.62, 2.49, 1.72, 2.54, 2.68, 2.59, 2.51]
   dsa_vals = [2.1, 2.5, 3.0, 2.8, 3.4, 3.9, 2.2, 2.6, 3.1, 2.4, -3.5, 2.7, 3.3, 2.9, 2.3]
   hi_vals = [0.98, 1.01, 1.04, 1.02, 1.06, 1.08, 0.99, 1.00, 1.03, 0.97, 0.81, 1.01, 1.05, 1.02, 1.00]
   wing_nums = list(range(1, len(ci_vals) + 1))

   gw.show()
   app.processEvents()
   gw.update_graphs(ci_vals, dsa_vals, hi_vals, wing_numbers=wing_nums)
   app.processEvents()

   with tempfile.TemporaryDirectory() as t:
    tmp = Path(t)
    gw.set_export_context(tmp, "Семья_Карника_1")
    self.assertEqual(gw._export_save_dir, tmp)
    self.assertEqual(gw._export_sample_name, "Семья_Карника_1")

    # Экспорт PNG для стиля 2 (Excel Карташёва)
    png_style2 = gw.save_visible_graphs_png(tmp / "graphs_style2.png", dpi=200)
    self.assertTrue(png_style2.exists())
    self.assertGreater(png_style2.stat().st_size, 10_000)
    self.assertEqual(png_style2.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
    with Image.open(png_style2) as im2:
     self.assertEqual(im2.format, "PNG")
     self.assertGreater(im2.width, 500)
     self.assertGreater(im2.height, 500)

    # Переключение на стиль 3 («Порода пчел»)
    gw.combo_chart_style.setCurrentIndex(3)
    app.processEvents()

    self.assertFalse(gw.graph_pies.isHidden())
    self.assertTrue(gw.graph_pies.isVisible())
    self.assertIsNotNone(gw.graph_pies._pixmap)
    self.assertFalse(gw.graph_pies._pixmap.isNull())

    # При combo_2d_mode == 0 в стиле 3 верхняя 2D-карта скрыта
    self.assertEqual(gw.combo_2d_mode.currentIndex(), 0)
    self.assertTrue(gw.graph_map_2d.isHidden())

    for lbl in (gw.graph_ci, gw.graph_dsa, gw.graph_hi):
     self.assertIsNotNone(lbl._pixmap)
     self.assertFalse(lbl._pixmap.isNull())

    # Экспорт PNG для стиля 3 («Порода пчел»)
    png_style3 = gw.save_visible_graphs_png(tmp / "graphs_style3.png", dpi=200)
    self.assertTrue(png_style3.exists())
    self.assertGreater(png_style3.stat().st_size, 10_000)
    self.assertEqual(png_style3.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
    with Image.open(png_style3) as im3:
     self.assertEqual(im3.format, "PNG")
     self.assertGreater(im3.width, 500)
     self.assertGreater(im3.height, 500)

    # При переключении combo_2d_mode == 1 в стиле 3 верхняя 2D-карта показывается
    gw.combo_2d_mode.setCurrentIndex(1)
    app.processEvents()
    self.assertFalse(gw.graph_map_2d.isHidden())
    self.assertTrue(gw.graph_map_2d.isVisible())
    self.assertIsNotNone(gw.graph_map_2d._pixmap)
    self.assertFalse(gw.graph_map_2d._pixmap.isNull())
  finally:
   gw.close()

 def test_analysis_widget_traffic_light_rules_verdict_and_stats_footer(self):
  """Светофорная 5-колоночная таблица правил, плашка вердикта ЭЛИТА/НЕ ПРИГОДНА и мини-блок статистики 4x6 в AnalysisWidget."""
  aw = AnalysisWidget()
  try:
   aw.show()
   app.processEvents()

   # 1. Эталонная Карника (30 крыльев) -> 18 из 18, ЭЛИТА
   carnica_wings = [
    self._make_analyzed_wing(
     round(2.82 + (i % 4) * 0.04, 4),
     round(3.40 + (i % 5) * 0.25, 4),
     round(1.050 + (i % 5) * 0.010, 4),
    )
    for i in range(30)
   ]
   aw.update_statistics(carnica_wings, target_breed="Carnica")
   app.processEvents()

   self.assertEqual(aw.analysis_table.columnCount(), 5)
   self.assertEqual(aw.analysis_table.horizontalHeaderItem(4).text(), "Правило расчёта")
   self.assertEqual(aw.analysis_table.item(0, 2).text(), "30")
   self.assertTrue(bool(aw.analysis_table.item(1, 4).text().strip()))
   # Светофорная зелёная подсветка на строке штрафа (0 неидентифицированных -> #d3f9d8)
   self.assertEqual(aw.analysis_table.item(1, 2).background().color().name().lower(), "#d3f9d8")

   self.assertFalse(aw.verdict_banner.isHidden())
   self.assertTrue(aw.verdict_banner.isVisible())
   self.assertIn("18 из 18", aw.lbl_verdict_score.text())
   self.assertIn("ЭЛИТА", aw.lbl_verdict_title.text())

   # Сводный статистический блок под results_table: 4 строки x 6 колонок, results_table.rowCount() == 30
   self.assertFalse(aw.results_stats_frame.isHidden())
   self.assertEqual(aw.results_stats_table.rowCount(), 4)
   self.assertEqual(aw.results_stats_table.columnCount(), 6)
   row_labels = [aw.results_stats_table.item(r, 0).text() for r in range(4)]
   self.assertIn("CI", row_labels[0])
   self.assertIn("% Алпатова", row_labels[1])
   self.assertIn("DsA", row_labels[2])
   self.assertIn("HI", row_labels[3])
   for r in range(4):
    for c in range(1, 6):
     txt = aw.results_stats_table.item(r, c).text().strip()
     self.assertTrue(bool(txt) and txt != "-")
   self.assertEqual(aw.results_table.rowCount(), 30)

   # 2. Гибридная / помесная проба (все крылья вне стандартов пород) -> НЕ ПРИГОДНА
   hybrid_wings = [
    self._make_analyzed_wing(
     round(1.45 + (i % 4) * 0.04, 4),
     round(5.20 + (i % 4) * 0.20, 4),
     round(1.28 + (i % 4) * 0.02, 4),
    )
    for i in range(12)
   ]
   aw.update_statistics(hybrid_wings, target_breed="auto")
   app.processEvents()

   self.assertFalse(aw.verdict_banner.isHidden())
   self.assertIn("НЕ ПРИГОДНА", aw.lbl_verdict_title.text())
   self.assertEqual(aw.results_table.rowCount(), 12)
   self.assertEqual(aw.results_stats_table.rowCount(), 4)
   self.assertEqual(aw.results_stats_table.columnCount(), 6)
  finally:
   aw.close()

 def test_batch_widget_apiary_summary_filters_sort_excel_and_png(self):
  """Сводка по пасеке, сортировка с закреплением ИТОГО, фильтры/сброс, 13-колоночный Excel со Ср./Мин./Макс. и PNG-сводка."""
  import openpyxl
  from PIL import Image
  from neurowings.ui.batch_widget import BatchResultsWidget

  # 4 семьи разных непересекающихся пород и разных баллов с реальной 8-точечной геометрией (переживает reanalyze_wings=True)
  # 1. Эксклюзивная эталонная Карника (CI > 3.29, DsA > 5.0, HI > 1.21 -> строго Carnica, 18/18 Элита)
  carnica_wings = [
   self._make_geometric_wing(
    3.45 + (i % 4) * 0.05,
    6.20 + (i % 5) * 0.25,
    1.230 + (i % 5) * 0.010,
   )
   for i in range(30)
  ]
  # 2. Эксклюзивная Среднерусская (CI < 1.73, DsA < -2.88) с умеренным разбросом и парой помесных крыльев
  mellifera_wings = [
   self._make_geometric_wing(
    1.45 + (i % 5) * 0.06,
    -6.0 + (i % 5) * 0.6,
    0.74 + (i % 5) * 0.03,
   )
   for i in range(18)
  ] + [
   self._make_geometric_wing(1.48, 5.4, 1.30),
   self._make_geometric_wing(1.52, 5.6, 1.32),
  ]
  # 3. Эксклюзивная Кавказская (CI ~ 2.25, DsA ~ -2.2, HI ~ 0.80) с заметным разбросом (средний балл)
  caucasica_wings = [
   self._make_geometric_wing(
    2.18 + (i % 5) * 0.04,
    -2.55 + (i % 5) * 0.14,
    0.75 + (i % 5) * 0.025,
   )
   for i in range(15)
  ] + [
   self._make_geometric_wing(1.46, 5.3, 1.29)
   for _ in range(4)
  ]
  # 4. Помесь вне стандартов -> НЕ ПРИГОДНА
  hybrid_wings = [
   self._make_geometric_wing(
    1.45 + (i % 4) * 0.04,
    5.20 + (i % 4) * 0.20,
    1.28 + (i % 4) * 0.02,
   )
   for i in range(12)
  ]

  with tempfile.TemporaryDirectory() as t:
   tmp = Path(t)
   images = {
    str(tmp / "fam2_mellifera.jpg"): ImageData(tmp / "fam2_mellifera.jpg", wings=mellifera_wings),
    str(tmp / "fam1_carnica.jpg"): ImageData(tmp / "fam1_carnica.jpg", wings=carnica_wings),
    str(tmp / "fam4_hybrid.jpg"): ImageData(tmp / "fam4_hybrid.jpg", wings=hybrid_wings),
    str(tmp / "fam3_caucasica.jpg"): ImageData(tmp / "fam3_caucasica.jpg", wings=caucasica_wings),
   }
   merged_entry = {
    "name": "Сводная_проба",
    "files_count": 2,
    "wings": carnica_wings[:10] + mellifera_wings[:10],
   }

   bw = BatchResultsWidget()
   try:
    bw.show()
    app.processEvents()
    bw.update_batch_results(images, merged_entry=merged_entry)
    app.processEvents()

    # 1. KPI-шапка пасеки видима и содержит Ср./Мин./Макс.
    self.assertFalse(bw.apiary_summary_frame.isHidden())
    self.assertTrue(bw.apiary_summary_frame.isVisible())
    self.assertIn("Семей: 4", bw.apiary_kpi_label.text())
    metrics_text = bw.apiary_metrics_label.text()
    self.assertIn("ср.", metrics_text)
    self.assertIn("мин", metrics_text)
    self.assertIn("макс", metrics_text)

    self.assertEqual(bw.batch_table.rowCount(), 5)
    self.assertTrue(bw.batch_table.item(0, 0).text().startswith("🔗 ИТОГО:"))
    initial_scores = [int(bw.batch_table.item(r, 9).text()) for r in range(1, 5)]
    self.assertGreaterEqual(len(set(initial_scores)), 3)

    # 2. Сортировка по столбцу 9 (Баллы (из 18)) меняет порядок, но строка 0 всегда "🔗 ИТОГО:..."
    bw.batch_table.horizontalHeader().sectionClicked.emit(9)
    app.processEvents()
    self.assertTrue(bw.batch_table.item(0, 0).text().startswith("🔗 ИТОГО:"))
    scores_desc = [int(bw.batch_table.item(r, 9).text()) for r in range(1, 5)]
    names_desc = [bw.batch_table.item(r, 0).text() for r in range(1, 5)]
    self.assertEqual(scores_desc, sorted(scores_desc, reverse=True))

    bw.batch_table.horizontalHeader().sectionClicked.emit(9)
    app.processEvents()
    self.assertTrue(bw.batch_table.item(0, 0).text().startswith("🔗 ИТОГО:"))
    scores_asc = [int(bw.batch_table.item(r, 9).text()) for r in range(1, 5)]
    names_asc = [bw.batch_table.item(r, 0).text() for r in range(1, 5)]
    self.assertEqual(scores_asc, sorted(scores_asc))
    self.assertNotEqual(names_asc, names_desc)

    # 3. Фильтры spin_min_score и combo_breed_filter уменьшают строки семей, сохраняя строку 0 "🔗 ИТОГО:..."
    bw.spin_min_score.setValue(17)
    app.processEvents()
    self.assertLess(bw.batch_table.rowCount(), 5)
    self.assertGreaterEqual(bw.batch_table.rowCount(), 2)
    self.assertTrue(bw.batch_table.item(0, 0).text().startswith("🔗 ИТОГО:"))
    for r in range(1, bw.batch_table.rowCount()):
     self.assertGreaterEqual(int(bw.batch_table.item(r, 9).text()), 17)

    bw.btn_reset_filters.click()
    app.processEvents()
    self.assertEqual(bw.batch_table.rowCount(), 5)

    carnica_idx = bw.combo_breed_filter.findText("Карника (Carnica)")
    self.assertGreater(carnica_idx, 0)
    bw.combo_breed_filter.setCurrentIndex(carnica_idx)
    app.processEvents()
    self.assertEqual(bw.batch_table.rowCount(), 2)
    self.assertTrue(bw.batch_table.item(0, 0).text().startswith("🔗 ИТОГО:"))
    self.assertEqual(bw.batch_table.item(1, 8).text(), "Карника (Carnica)")

    bw.btn_reset_filters.click()
    app.processEvents()
    self.assertEqual(bw.batch_table.rowCount(), 5)

    # 4. export_batch_to_excel: 13 колонок + 3 итоговые строки Ср./Мин./Макс. + числовые типы
    xlsx_path = bw.export_batch_to_excel(tmp / "batch.xlsx")
    self.assertTrue(xlsx_path.exists())
    wb = openpyxl.load_workbook(xlsx_path)
    try:
     ws = wb["Сводная таблица"]
     self.assertEqual(ws.max_column, 13)
     headers = [ws.cell(1, c).value for c in range(1, 14)]
     self.assertEqual(headers[10], "ММ п%")
     self.assertEqual(headers[11], "ММ Б (из 18)")
     self.assertEqual(headers[12], "Пригодность")

     # 1 заголовок + 1 merged + 4 семьи + 3 итоговые строки = 9 строк
     self.assertEqual(ws.max_row, 9)
     self.assertEqual(ws.cell(7, 1).value, "Ср.")
     self.assertEqual(ws.cell(8, 1).value, "Мин.")
     self.assertEqual(ws.cell(9, 1).value, "Макс.")

     # Проверяем числовые типы в ячейках данных и итогов
     for col_idx in (2, 3, 10, 12):
      val = ws.cell(3, col_idx).value
      self.assertIsInstance(val, int)
      self.assertNotIsInstance(val, bool)
     for col_idx in (4, 5, 6, 7, 8, 11):
      val = ws.cell(3, col_idx).value
      self.assertIsInstance(val, (int, float))
     for sum_row in (7, 8, 9):
      for col_idx in (2, 3, 4, 5, 6, 7, 8, 10, 11, 12):
       val = ws.cell(sum_row, col_idx).value
       self.assertIsInstance(val, (int, float))
     self.assertEqual(ws.cell(8, 10).value, min(initial_scores))
     self.assertEqual(ws.cell(9, 10).value, max(initial_scores))
    finally:
     wb.close()

    # 5. export_summary_to_png: валидный PNG > 20 KB
    png_path = bw.export_summary_to_png(tmp / "summary.png", dpi=200)
    self.assertTrue(png_path.exists())
    self.assertGreater(png_path.stat().st_size, 20_000)
    self.assertEqual(png_path.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
    with Image.open(png_path) as im_sum:
     self.assertEqual(im_sum.format, "PNG")
     self.assertGreater(im_sum.width, 1000)
     self.assertGreater(im_sum.height, 800)
   finally:
    bw.close()

 # === НОВЫЕ ТЕСТЫ v2.6.0 ===

 def test_ai_interpreter_config_failover_cache_offline_and_markdown(self):
  """Резолвер конфига ИИ, санитизация/Markdown, кэш, failover (503 и черновик), офлайн и защита ключа."""
  import json
  from unittest.mock import patch
  from urllib.error import HTTPError, URLError
  from neurowings.core import ai_interpreter as ai

  embedded_mock = {
   "base_url": "https://mock-ai.local/v1",
   "api_key": "sk-uf-embedded-mock-1234567890",
   "primary_model": ai.DEFAULT_AI_PRIMARY_MODEL,
   "fallback_model": ai.DEFAULT_AI_FALLBACK_MODEL,
   "has_embedded_key": True,
  }

  # 1. resolve_effective_ai_config: embedded, custom, миграция gpt-4o-mini и явное выключение
  with patch.object(ai, "get_embedded_ai_defaults", return_value=embedded_mock):
   cfg_emb = ai.resolve_effective_ai_config({}, "")
   self.assertEqual(cfg_emb["key_source"], "embedded")
   self.assertEqual(cfg_emb["api_key"], embedded_mock["api_key"])
   self.assertEqual(cfg_emb["base_url"], "https://mock-ai.local/v1")
   self.assertEqual(cfg_emb["primary_model"], ai.DEFAULT_AI_PRIMARY_MODEL)
   self.assertEqual(cfg_emb["fallback_model"], ai.DEFAULT_AI_FALLBACK_MODEL)
   self.assertTrue(cfg_emb["enabled"])
   self.assertTrue(cfg_emb["auto_enabled"])
   self.assertTrue(cfg_emb["has_embedded_key"])
   self.assertNotEqual(cfg_emb["masked_key"], embedded_mock["api_key"])
   self.assertIn("...", cfg_emb["masked_key"])

   cfg_custom = ai.resolve_effective_ai_config(
    {
     "base_url": "https://custom-ai.local/v1",
     "model": "custom-primary",
     "fallback_model": "custom-fallback",
     "enabled": True,
     "auto_enabled": False,
    },
    "sk-custom-user-key-987654321",
   )
   self.assertEqual(cfg_custom["key_source"], "custom")
   self.assertEqual(cfg_custom["api_key"], "sk-custom-user-key-987654321")
   self.assertEqual(cfg_custom["base_url"], "https://custom-ai.local/v1")
   self.assertEqual(cfg_custom["primary_model"], "custom-primary")
   self.assertEqual(cfg_custom["fallback_model"], "custom-fallback")
   self.assertTrue(cfg_custom["enabled"])
   self.assertFalse(cfg_custom["auto_enabled"])

   cfg_migrated = ai.resolve_effective_ai_config(
    {"model": "gpt-4o-mini", "enabled": False, "auto_enabled": False},
    "",
   )
   self.assertEqual(cfg_migrated["key_source"], "embedded")
   self.assertEqual(cfg_migrated["primary_model"], ai.DEFAULT_AI_PRIMARY_MODEL)
   self.assertTrue(cfg_migrated["enabled"])
   self.assertTrue(cfg_migrated["auto_enabled"])

   cfg_disabled = ai.resolve_effective_ai_config(
    {"enabled": False, "auto_enabled": False, "ai_v2_configured": True},
    "",
   )
   self.assertEqual(cfg_disabled["key_source"], "embedded")
   self.assertFalse(cfg_disabled["enabled"])
   self.assertFalse(cfg_disabled["auto_enabled"])

  # 2. sanitize_ai_text и render_ai_markdown_to_html
  dirty_text = (
   "<think>скрытые рассуждения</think>\n"
   "Семья \u2014 чистая Карника, 10\u201315 рамок.\n"
   "<think>незакрытый черновик"
  )
  cleaned = ai.sanitize_ai_text(dirty_text)
  self.assertNotIn("<think>", cleaned)
  self.assertNotIn("скрытые", cleaned)
  self.assertNotIn("незакрытый", cleaned)
  self.assertNotIn("\u2014", cleaned)
  self.assertNotIn("\u2013", cleaned)
  self.assertEqual(cleaned, "Семья - чистая Карника, 10-15 рамок.")

  rendered = ai.render_ai_markdown_to_html("<stub>\n### Заголовок\n- **пункт**")
  self.assertIn("&lt;stub&gt;", rendered)
  self.assertNotIn("<stub>", rendered)
  self.assertIn("<h4", rendered)
  self.assertIn("Заголовок", rendered)
  self.assertIn("<ul", rendered)
  self.assertIn("<li", rendered)
  self.assertIn("<b>пункт</b>", rendered)
  self.assertNotIn("<hr", rendered.lower())

  rendered_with_rule = ai.render_ai_markdown_to_html("<stub>\n---\n### Заголовок\n- **пункт**")
  self.assertNotIn("<hr", rendered_with_rule.lower())

  # 3. request_ai_interpretation (детерминированно, без реальной сети)
  class _FakeHTTPResponse:
   def __init__(self, body_dict, headers=None):
    self._raw = json.dumps(body_dict, ensure_ascii=False).encode("utf-8")
    self.headers = dict(headers or {})

   def read(self):
    return self._raw

   def __enter__(self):
    return self

   def __exit__(self, exc_type, exc, tb):
    return False

  flagship_raw = (
   "<think>внутренний план</think>"
   "### Главный итог\n"
   "Перед вами эталонная чистопородная Карника \u2014 18 из 18 баллов, 10\u201315 сильных рамок.\n"
   "### Что делать пчеловоду дальше\n"
   "- Использовать семью как племенную для вывода маток и трутней."
  )
  fallback_raw = (
   "### Главный итог\n"
   "Резервная модель подтверждает чистопородную Карнику с ровными крыльями и уверенным стандартом.\n"
   "### Что делать пчеловоду дальше\n"
   "- Проверить миролюбие, усидчивость на сотах и зимовку."
  )

  ai.clear_ai_cache()
  try:
   # (a) Успешный ответ Флагмана + кэш + force_refresh
   calls_a = []

   def _urlopen_a(req, timeout=None, context=None):
    body = json.loads(req.data.decode("utf-8"))
    calls_a.append((body.get("model"), req.get_header("X-no-cache")))
    return _FakeHTTPResponse(
     {
      "model": body.get("model"),
      "choices": [{"finish_reason": "stop", "message": {"content": flagship_raw}}],
     },
     headers={"X-Router-Provider": "mock-primary", "X-Router-Model": "primary-m"},
    )

   payload_a = {"sample_name": "Семья_A", "total_score": 18, "wings_valid": 30}
   with patch.object(ai, "has_internet_connection", return_value=True), patch.object(
    ai, "urlopen", side_effect=_urlopen_a
   ):
    res1 = ai.request_ai_interpretation(
     payload_a,
     api_key="sk-test-flagship",
     base_url="https://mock-ai.local/v1",
     primary_model="primary-m",
     fallback_model="fallback-m",
    )
    self.assertTrue(res1["ok"])
    self.assertFalse(res1["used_fallback"])
    self.assertFalse(res1["from_cache"])
    self.assertFalse(res1["offline"])
    self.assertNotIn("\u2014", res1["text"])
    self.assertNotIn("\u2013", res1["text"])
    self.assertNotIn("<think>", res1["text"])
    self.assertEqual(len(calls_a), 1)
    self.assertEqual(calls_a[0][0], "primary-m")

    res2 = ai.request_ai_interpretation(
     payload_a,
     api_key="sk-test-flagship",
     base_url="https://mock-ai.local/v1",
     primary_model="primary-m",
     fallback_model="fallback-m",
    )
    self.assertTrue(res2["ok"])
    self.assertTrue(res2["from_cache"])
    self.assertFalse(res2["used_fallback"])
    self.assertEqual(res2["text"], res1["text"])
    self.assertEqual(len(calls_a), 1)

    res3 = ai.request_ai_interpretation(
     payload_a,
     api_key="sk-test-flagship",
     base_url="https://mock-ai.local/v1",
     primary_model="primary-m",
     fallback_model="fallback-m",
     force_refresh=True,
    )
    self.assertTrue(res3["ok"])
    self.assertFalse(res3["from_cache"])
    self.assertEqual(len(calls_a), 2)
    self.assertEqual(calls_a[1][1], "true")

   # (b) Флагман падает (HTTP 503) -> автоматический fallback на fallback_model
   calls_b = []

   def _urlopen_b(req, timeout=None, context=None):
    body = json.loads(req.data.decode("utf-8"))
    model = body.get("model")
    calls_b.append(model)
    if model == "primary-m":
     raise HTTPError(req.full_url, 503, "Service Unavailable", {}, None)
    return _FakeHTTPResponse(
     {
      "model": model,
      "choices": [{"finish_reason": "stop", "message": {"content": fallback_raw}}],
     },
     headers={"X-Router-Provider": "mock-fallback", "X-Router-Model": "fallback-m"},
    )

   payload_b = {"sample_name": "Семья_B", "total_score": 16, "wings_valid": 30}
   with patch.object(ai, "has_internet_connection", return_value=True), patch.object(
    ai, "urlopen", side_effect=_urlopen_b
   ):
    res_b = ai.request_ai_interpretation(
     payload_b,
     api_key="sk-test-503",
     base_url="https://mock-ai.local/v1",
     primary_model="primary-m",
     fallback_model="fallback-m",
    )
    self.assertTrue(res_b["ok"])
    self.assertTrue(res_b["used_fallback"])
    self.assertFalse(res_b["from_cache"])
    self.assertEqual(res_b["model_used"], "fallback-m")
    self.assertEqual(calls_b, ["primary-m", "fallback-m"])
    self.assertIn("Резервная модель", res_b["text"])

   # (c) Флагман отдаёт обрезанный черновик рассуждений с finish_reason="length" -> fallback
   calls_c = []
   truncated_draft = (
    "Хорошо, мне нужно проанализировать входной JSON с показателями морфометрии "
    "крыльев этой пчелосемьи и сначала аккуратно разобрать все числа"
   )

   def _urlopen_c(req, timeout=None, context=None):
    body = json.loads(req.data.decode("utf-8"))
    model = body.get("model")
    calls_c.append(model)
    if model == "primary-m":
     return _FakeHTTPResponse(
      {
       "model": model,
       "choices": [{"finish_reason": "length", "message": {"content": truncated_draft}}],
      },
      headers={"X-Router-Provider": "mock-primary", "X-Router-Model": "primary-m"},
     )
    return _FakeHTTPResponse(
     {
      "model": model,
      "choices": [{"finish_reason": "stop", "message": {"content": fallback_raw}}],
     },
     headers={"X-Router-Provider": "mock-fallback", "X-Router-Model": "fallback-m"},
    )

   payload_c = {"sample_name": "Семья_C", "total_score": 15, "wings_valid": 30}
   with patch.object(ai, "has_internet_connection", return_value=True), patch.object(
    ai, "urlopen", side_effect=_urlopen_c
   ):
    res_c = ai.request_ai_interpretation(
     payload_c,
     api_key="sk-test-draft",
     base_url="https://mock-ai.local/v1",
     primary_model="primary-m",
     fallback_model="fallback-m",
    )
    self.assertTrue(res_c["ok"])
    self.assertTrue(res_c["used_fallback"])
    self.assertFalse(res_c["from_cache"])
    self.assertEqual(calls_c, ["primary-m", "fallback-m"])
    self.assertNotIn("Хорошо, мне нужно", res_c["text"])
    self.assertIn("Резервная модель", res_c["text"])

   # (d) Офлайн (has_internet_connection=False) -> ok=False, offline=True
   payload_d = {"sample_name": "Семья_D", "total_score": 14, "wings_valid": 30}
   with patch.object(ai, "has_internet_connection", return_value=False), patch.object(
    ai, "urlopen", side_effect=AssertionError("urlopen не должен вызываться в офлайне")
   ):
    res_d = ai.request_ai_interpretation(
     payload_d,
     api_key="sk-test-offline",
     base_url="https://mock-ai.local/v1",
     primary_model="primary-m",
     fallback_model="fallback-m",
    )
    self.assertFalse(res_d["ok"])
    self.assertTrue(res_d["offline"])
    self.assertTrue(res_d["error_ru"])

   # (e) Падение обеих моделей: секретный api_key НЕ попадает в error_ru
   secret_key = "sk-uf-topsecret-never-leak-99887766"
   payload_e = {"sample_name": "Семья_E", "total_score": 12, "wings_valid": 30}

   def _urlopen_both_fail(req, timeout=None, context=None):
    raise URLError(f"upstream failed with bearer {secret_key}")

   with patch.object(ai, "has_internet_connection", return_value=True), patch.object(
    ai, "urlopen", side_effect=_urlopen_both_fail
   ):
    res_e = ai.request_ai_interpretation(
     payload_e,
     api_key=secret_key,
     base_url="https://mock-ai.local/v1",
     primary_model="primary-m",
     fallback_model="fallback-m",
    )
    self.assertFalse(res_e["ok"])
    self.assertFalse(res_e["offline"])
    self.assertTrue(res_e["error_ru"])
    self.assertNotIn(secret_key, res_e["error_ru"])
    self.assertNotIn("topsecret", res_e["error_ru"])
  finally:
   ai.clear_ai_cache()

 def test_offline_human_explanation_and_90_pct_hint(self):
  """Офлайн-разбор на эталоне (18/18), пробе 90-99.9% (4 б.), малой пробе (12 кр.), помеси (<5) и п.6 AnalysisWidget."""
  from neurowings.core.ai_interpreter import build_offline_human_explanation
  from neurowings.core.colony_analysis import analyze_colony

  def _assert_clean_html(html_text: str):
   self.assertTrue(html_text.strip())
   self.assertNotIn("\u2014", html_text)
   self.assertNotIn("\u2013", html_text)
   self.assertNotIn("<hr", html_text.lower())

  # 1. Эталонная Карника 30 крыльев (18/18)
  wings_elite = [
   self._make_geometric_wing(
    2.75 + (i % 5 - 2) * 0.03,
    4.5 + (i % 5 - 2) * 0.15,
    1.05 + (i % 5 - 2) * 0.01,
   )
   for i in range(30)
  ]
  res_elite = analyze_colony(wings_elite, reanalyze_wings=False)
  self.assertEqual(res_elite.eval_breed, "Carnica")
  self.assertEqual(res_elite.total_score, 18)
  self.assertEqual(res_elite.max_possible_score, 18)
  html_elite = build_offline_human_explanation(res_elite, wings_elite)
  _assert_clean_html(html_elite)
  self.assertIn("Элита", html_elite)
  self.assertIn("18 из 18", html_elite)
  self.assertIn("Карника", html_elite)
  self.assertNotIn("Важно про размер пробы", html_elite)

  # 2. Проба с 90-99.9% (breed_score == 4) -> упоминает правило 90%/100%
  wings_90 = [
   self._make_geometric_wing(
    2.75 + (i % 5 - 2) * 0.03,
    5.5 + (i % 5 - 2) * 0.15,
    0.960 + ((i % 6) - 2.5) * 0.012,
   )
   for i in range(30)
  ]
  res_90 = analyze_colony(wings_90, reanalyze_wings=False)
  self.assertEqual(res_90.eval_breed, "Carnica")
  self.assertGreaterEqual(res_90.breed_match_pct, 90.0)
  self.assertLess(res_90.breed_match_pct, 100.0)
  self.assertLess(round(res_90.breed_match_pct, 1), 100.0)
  self.assertEqual(res_90.breed_score, 4)
  html_90 = build_offline_human_explanation(res_90, wings_90)
  _assert_clean_html(html_90)
  self.assertIn("100.0%", html_90)
  self.assertIn("90.0%", html_90)
  self.assertIn("4 балла", html_90)

  # 3. Малая проба 12 крыльев -> предупреждение про малую пробу
  wings_small = wings_elite[:12]
  res_small = analyze_colony(wings_small, reanalyze_wings=False)
  html_small = build_offline_human_explanation(res_small, wings_small)
  _assert_clean_html(html_small)
  self.assertIn("Важно про размер пробы", html_small)
  self.assertIn("12 крыльев", html_small)
  self.assertIn("от 30 крыльев", html_small)

  # 4. Помесь (<5) -> советы по замене матки / мёду
  wings_hyb = [
   self._make_geometric_wing(
    1.45 + (i % 4) * 0.04,
    5.20 + (i % 4) * 0.20,
    1.28 + (i % 4) * 0.02,
   )
   for i in range(30)
  ]
  res_hyb = analyze_colony(wings_hyb, reanalyze_wings=False)
  self.assertLess(res_hyb.total_score, 5)
  html_hyb = build_offline_human_explanation(res_hyb, wings_hyb)
  _assert_clean_html(html_hyb)
  self.assertIn("замену матки", html_hyb)
  self.assertTrue("на мёд" in html_hyb or "медосбору" in html_hyb)

  # 5. AnalysisWidget на пробе 90-99.9%: п.6 и tooltip содержат пояснение про >90% / 100%
  aw = AnalysisWidget()
  try:
   aw.update_statistics(wings_90)
   app.processEvents()
   row_6 = None
   for r in range(aw.analysis_table.rowCount()):
    num_item = aw.analysis_table.item(r, 0)
    if num_item is not None and num_item.text().strip() == "6":
     row_6 = r
     break
   self.assertIsNotNone(row_6)
   self.assertEqual(aw.analysis_table.item(row_6, 3).text().strip(), "4")
   rule_text = aw.analysis_table.item(row_6, 4).text()
   tip_text = aw.analysis_table.item(row_6, 1).toolTip()
   self.assertIn(">90%", rule_text)
   self.assertIn("100%", rule_text)
   self.assertIn(">90%", tip_text)
   self.assertIn("100%", tip_text)
  finally:
   aw.close()

 def test_interpretation_widgets_auto_ai_and_copy(self):
  """InterpretationWidget и GlobalInterpretationWidget: set_llm, статус-бейдж, _base_html+_llm_html, preserve_llm и copy."""
  import time
  from unittest.mock import patch
  from neurowings.ui import interpretation_widget as iw_mod
  from neurowings.ui.interpretation_widget import (
   GlobalInterpretationWidget,
   InterpretationWidget,
  )

  def _wait_ai(widget, timeout_sec: float = 5.0):
   deadline = time.monotonic() + timeout_sec
   while widget._is_request_running() and time.monotonic() < deadline:
    app.processEvents()
    time.sleep(0.01)
   if widget._request is not None:
    widget._request.wait(1000)
   app.processEvents()

  carnica_wings = [
   self._make_geometric_wing(
    2.75 + (i % 5 - 2) * 0.03,
    4.5 + (i % 5 - 2) * 0.15,
    1.05 + (i % 5 - 2) * 0.01,
   )
   for i in range(25)
  ]
  mellifera_wings = [
   self._make_geometric_wing(
    1.65 + (i % 5 - 2) * 0.03,
    -4.5 + (i % 5 - 2) * 0.20,
    0.78 + (i % 5 - 2) * 0.01,
   )
   for i in range(25)
  ]

  # 1. InterpretationWidget
  iw = InterpretationWidget()
  try:
   self.assertIn("выключен", iw.lbl_ai_status.text())
   iw.set_llm(
    None,
    "primary-m",
    True,
    auto_enabled=True,
    api_key="sk-test",
    fallback_model="fallback-m",
   )
   self.assertTrue(iw.llm_enabled)
   self.assertTrue(iw.auto_ai_enabled)
   self.assertEqual(iw.llm_api_key, "sk-test")
   self.assertEqual(iw.llm_fallback_model, "fallback-m")
   self.assertIn("авто", iw.lbl_ai_status.text())

   iw.update_interpretation(
    carnica_wings,
    aggregate_meta={"sample_name": "Семья_Исходная", "files_count": 2},
   )
   app.processEvents()
   self.assertTrue(iw._base_html.strip())
   self.assertEqual(iw._llm_html, "")
   self.assertIn("Что получилось простыми словами", iw.text_edit.toPlainText())
   self.assertIn("Семья_Исходная", iw.text_edit.toPlainText())

   flagship_res = {
    "ok": True,
    "text": "### Главный итог\nФлагман подтвердил сильную Карнику.",
    "model_used": "primary-m",
    "provider_used": "mock",
    "used_fallback": False,
    "from_cache": False,
    "offline": False,
    "error_ru": "",
   }
   with patch.object(iw_mod, "request_ai_interpretation", return_value=flagship_res):
    iw.request_llm(force_refresh=True)
    _wait_ai(iw)

   self.assertTrue(iw._base_html.strip())
   self.assertTrue(iw._llm_html.strip())
   plain_flag = iw.text_edit.toPlainText()
   self.assertIn("Что получилось простыми словами", plain_flag)
   self.assertIn("Флагман подтвердил сильную Карнику.", plain_flag)
   self.assertIn("Флагман", plain_flag)
   self.assertIn("авто", iw.lbl_ai_status.text())

   # Сохранение блока ИИ при set_merged_sample_name (preserve_llm=True)
   saved_llm_html = iw._llm_html
   iw.set_merged_sample_name("Семья_Новое_Имя")
   app.processEvents()
   self.assertEqual(iw._llm_html, saved_llm_html)
   plain_renamed = iw.text_edit.toPlainText()
   self.assertIn("Семья_Новое_Имя", plain_renamed)
   self.assertIn("Флагман подтвердил сильную Карнику.", plain_renamed)
   self.assertIn("Флагман", plain_renamed)

   # Кнопка btn_copy
   QApplication.clipboard().clear()
   iw.btn_copy.click()
   app.processEvents()
   clip_iw = QApplication.clipboard().text()
   self.assertIn("Семья_Новое_Имя", clip_iw)
   self.assertIn("Флагман подтвердил сильную Карнику.", clip_iw)
   self.assertIn("Скопировано", iw.btn_copy.text())

   # Резервная модель -> бейдж Резерв
   fallback_res = {
    "ok": True,
    "text": "### Главный итог\nРезервная модель подготовила разбор.",
    "model_used": "fallback-m",
    "provider_used": "mock",
    "used_fallback": True,
    "from_cache": False,
    "offline": False,
    "error_ru": "",
   }
   with patch.object(iw_mod, "request_ai_interpretation", return_value=fallback_res):
    iw.request_llm(force_refresh=True)
    _wait_ai(iw)

   plain_fb = iw.text_edit.toPlainText()
   self.assertIn("Что получилось простыми словами", plain_fb)
   self.assertIn("Резервная модель подготовила разбор.", plain_fb)
   self.assertIn("Резерв", plain_fb)

   # Офлайн-плашка + статус-бейдж Офлайн
   offline_res = {
    "ok": False,
    "text": "",
    "model_used": "",
    "provider_used": "",
    "used_fallback": False,
    "from_cache": False,
    "offline": True,
    "error_ru": "Нет подключения к интернету",
   }
   with patch.object(iw_mod, "request_ai_interpretation", return_value=offline_res):
    iw.request_llm(force_refresh=True)
    _wait_ai(iw)

   plain_off = iw.text_edit.toPlainText()
   self.assertIn("Что получилось простыми словами", plain_off)
   self.assertIn("Нет подключения к интернету", plain_off)
   self.assertIn("Офлайн", iw.lbl_ai_status.text())
  finally:
   iw.close()

  # 2. GlobalInterpretationWidget
  gw = GlobalInterpretationWidget()
  try:
   self.assertIn("выключен", gw.lbl_ai_status.text())
   gw.set_llm(
    None,
    "primary-m",
    True,
    auto_enabled=True,
    api_key="sk-test",
    fallback_model="fallback-m",
   )
   self.assertTrue(gw.llm_enabled)
   self.assertTrue(gw.auto_ai_enabled)
   self.assertEqual(gw.llm_api_key, "sk-test")
   self.assertEqual(gw.llm_fallback_model, "fallback-m")
   self.assertIn("авто", gw.lbl_ai_status.text())

   images = {
    "fam_carnica.jpg": ImageData(Path("fam_carnica.jpg"), wings=carnica_wings),
    "fam_mellifera.jpg": ImageData(Path("fam_mellifera.jpg"), wings=mellifera_wings),
   }
   gw.update_global(images)
   app.processEvents()
   self.assertTrue(gw._base_html.strip())
   self.assertEqual(gw._llm_html, "")
   self.assertIn("Сводка по пасеке", gw.text_edit.toPlainText())

   apiary_flagship = {
    "ok": True,
    "text": "### Общий облик пасеки\nФлагман оценил две сильные семьи.",
    "model_used": "primary-m",
    "provider_used": "mock",
    "used_fallback": False,
    "from_cache": False,
    "offline": False,
    "error_ru": "",
   }
   with patch.object(iw_mod, "request_ai_interpretation", return_value=apiary_flagship):
    gw.request_llm(force_refresh=True)
    _wait_ai(gw)

   plain_g_flag = gw.text_edit.toPlainText()
   self.assertIn("Сводка по пасеке", plain_g_flag)
   self.assertIn("Флагман оценил две сильные семьи.", plain_g_flag)
   self.assertIn("Флагман", plain_g_flag)

   QApplication.clipboard().clear()
   gw.btn_copy.click()
   app.processEvents()
   clip_gw = QApplication.clipboard().text()
   self.assertIn("Сводка по пасеке", clip_gw)
   self.assertIn("Флагман оценил две сильные семьи.", clip_gw)
   self.assertIn("Скопировано", gw.btn_copy.text())

   apiary_fallback = {
    "ok": True,
    "text": "### Общий облик пасеки\nРезервный разбор пасеки готов.",
    "model_used": "fallback-m",
    "provider_used": "mock",
    "used_fallback": True,
    "from_cache": False,
    "offline": False,
    "error_ru": "",
   }
   with patch.object(iw_mod, "request_ai_interpretation", return_value=apiary_fallback):
    gw.request_llm(force_refresh=True)
    _wait_ai(gw)

   plain_g_fb = gw.text_edit.toPlainText()
   self.assertIn("Сводка по пасеке", plain_g_fb)
   self.assertIn("Резервный разбор пасеки готов.", plain_g_fb)
   self.assertIn("Резерв", plain_g_fb)

   apiary_offline = {
    "ok": False,
    "text": "",
    "model_used": "",
    "provider_used": "",
    "used_fallback": False,
    "from_cache": False,
    "offline": True,
    "error_ru": "Нет подключения к интернету",
   }
   with patch.object(iw_mod, "request_ai_interpretation", return_value=apiary_offline):
    gw.request_llm(force_refresh=True)
    _wait_ai(gw)

   plain_g_off = gw.text_edit.toPlainText()
   self.assertIn("Сводка по пасеке", plain_g_off)
   self.assertIn("Нет подключения к интернету", plain_g_off)
   self.assertIn("Офлайн", gw.lbl_ai_status.text())
  finally:
   gw.close()

 def test_mainwindow_ai_embedded_key_never_saved_to_disk(self):
  """MainWindow подхватывает встроенный ключ из _load_gpt_config() и никогда не сохраняет его в keyring или JSON."""
  import json
  from unittest.mock import patch
  from neurowings.core import ai_interpreter as ai
  from neurowings.core import credential_store
  from neurowings.ui.main_window import MainWindow

  secret = "sk-uf-embedded-secret-test"
  embedded_defaults = {
   "api_key": secret,
   "base_url": ai.DEFAULT_AI_BASE_URL,
   "primary_model": ai.DEFAULT_AI_PRIMARY_MODEL,
   "fallback_model": ai.DEFAULT_AI_FALLBACK_MODEL,
   "has_embedded_key": True,
  }
  written_keys = []

  with tempfile.TemporaryDirectory() as t:
   tmp_home = Path(t)
   with patch.object(Path, "home", return_value=tmp_home), patch.object(
    credential_store, "read_key", return_value=""
   ), patch.object(
    credential_store, "write_key", side_effect=lambda k: written_keys.append(k)
   ), patch.object(
    ai, "get_embedded_ai_defaults", return_value=embedded_defaults
   ), patch.object(
    MainWindow, "_load_models"
   ):
    win = MainWindow()
    try:
     self.assertEqual(win.gpt_key_source, "embedded")
     self.assertTrue(win.gpt_enabled)
     self.assertTrue(win.gpt_auto_enabled)
     self.assertEqual(win.gpt_api_key, secret)
     self.assertEqual(win._gpt_config_path, tmp_home / ".neuroWingHybrid_gpt.json")

     win._save_gpt_config()

     self.assertEqual(written_keys, [""])
     self.assertNotIn(secret, written_keys)

     cfg_path = tmp_home / ".neuroWingHybrid_gpt.json"
     self.assertTrue(cfg_path.exists())
     raw_cfg = cfg_path.read_text(encoding="utf-8")
     self.assertNotIn(secret, raw_cfg)
     parsed_cfg = json.loads(raw_cfg)
     self.assertNotIn("api_key", parsed_cfg)
     self.assertTrue(parsed_cfg.get("ai_v2_configured"))
     self.assertTrue(parsed_cfg.get("enabled"))
     self.assertTrue(parsed_cfg.get("auto_enabled"))
    finally:
     win.close()

 def test_breed_score_mode_toggle_excel_vs_threshold_90(self):
  """Переключатель шкалы п.6 (Excel Карташёва 100% vs испр. порог 5 б. от 90%): математика, ИИ, PDF, синхронизация вкладок и сохранение."""
  from unittest.mock import patch
  from neurowings.core import (
   BREED_SCORE_MODE_EXCEL,
   BREED_SCORE_MODE_THRESHOLD_90,
   calculate_breed_match_score,
   analyze_colony,
   ai_interpreter as ai,
  )
  from neurowings.core.pdf_passport import generate_pdf_passport
  from neurowings.ui.main_window import MainWindow

  # 1. Полная таблица границ (монотонность без дыр в оценках)
  excel_cases = [
   (100.0, 5), (99.9, 4), (92.8, 4), (90.0, 4),
   (89.9, 3), (80.0, 3), (79.9, 2), (70.0, 2),
   (60.0, 1), (50.0, 0), (0.0, -5),
  ]
  for pct, expected in excel_cases:
   self.assertEqual(calculate_breed_match_score(pct, BREED_SCORE_MODE_EXCEL), expected)

  thresh90_cases = [
   (100.0, 5), (99.9, 5), (96.7, 5), (92.8, 5), (90.0, 5),
   (89.9, 4), (80.0, 4), (79.9, 3), (70.0, 3),
   (69.9, 2), (60.0, 2), (59.9, 1), (50.0, 1),
   (49.9, 0), (40.0, 0), (10.0, -3), (9.9, -4), (0.1, -4), (0.0, -5),
  ]
  for pct, expected in thresh90_cases:
   self.assertEqual(calculate_breed_match_score(pct, BREED_SCORE_MODE_THRESHOLD_90), expected)

  # 2. Семья Карники с вероятностью в диапазоне 90.0..99.9%
  wings_95 = [
   self._make_geometric_wing(
    2.75 + (i % 5 - 2) * 0.03,
    5.5 + (i % 5 - 2) * 0.15,
    0.960 + ((i % 6) - 2.5) * 0.012,
   )
   for i in range(30)
  ]

  res_excel = analyze_colony(wings_95, reanalyze_wings=False)
  self.assertEqual(res_excel.breed_score_mode, BREED_SCORE_MODE_EXCEL)
  self.assertTrue(90.0 <= res_excel.breed_match_pct < 100.0, f"got {res_excel.breed_match_pct}")
  self.assertEqual(res_excel.breed_score, 4)

  res_90 = analyze_colony(wings_95, reanalyze_wings=False, breed_score_mode=BREED_SCORE_MODE_THRESHOLD_90)
  self.assertEqual(res_90.breed_score_mode, BREED_SCORE_MODE_THRESHOLD_90)
  self.assertEqual(res_90.breed_score, 5)
  self.assertEqual(res_90.total_score, res_excel.total_score + 1)

  # 3. Payload и офлайн-разбор отражают оба режима
  pl_excel = ai.build_colony_ai_payload(res_excel, wings_95, sample_name="Test95")
  pl_90 = ai.build_colony_ai_payload(res_90, wings_95, sample_name="Test95")
  self.assertEqual(pl_excel["breed_score_mode"], BREED_SCORE_MODE_EXCEL)
  self.assertTrue(pl_excel["note_90_rule"])
  self.assertEqual(pl_90["breed_score_mode"], BREED_SCORE_MODE_THRESHOLD_90)
  self.assertFalse(pl_90["note_90_rule"])

  off_90 = ai.build_offline_human_explanation(res_90, wings=wings_95)
  self.assertIn("5 б. от 90%", off_90)

  # 4. PDF-паспорт в режиме threshold_90 генерируется корректно
  with tempfile.TemporaryDirectory() as t:
   tmp_home = Path(t)
   pdf_out = tmp_home / "passport_90.pdf"
   generate_pdf_passport(wings_95, pdf_out, sample_name="Test95", analysis_result=res_90)
   self.assertTrue(pdf_out.exists() and pdf_out.stat().st_size > 1000)

   # 5. Синхронизация переключателя в MainWindow между всеми вкладками и сохранение между запусками
   img = ImageData(path=tmp_home / "colony_95.jpg")
   img.wings = wings_95
   img.analyze_all_wings = lambda: None
   with patch.object(Path, "home", return_value=tmp_home), patch.object(MainWindow, "_load_models"):
    win = MainWindow()
    try:
     self.assertEqual(win.breed_score_mode, BREED_SCORE_MODE_EXCEL)
     win.images = {str(img.path): img}
     win.current_image = img
     win._update_analysis_widget()
     win._update_batch_widget()
     win._update_interpretation_widgets()
     self.assertEqual(win.analysis_widget.last_result.breed_score, 4)
     self.assertEqual(win.batch_widget.batch_results[str(img.path)]["score"], res_excel.total_score)

     # Переключаем на «5 б. от 90%» во вкладке анализа
     idx_90 = win.analysis_widget.score_mode_combo.findData(BREED_SCORE_MODE_THRESHOLD_90)
     self.assertGreaterEqual(idx_90, 0)
     win.analysis_widget.score_mode_combo.setCurrentIndex(idx_90)
     app.processEvents()

     self.assertEqual(win.breed_score_mode, BREED_SCORE_MODE_THRESHOLD_90)
     self.assertEqual(win.analysis_widget.last_result.breed_score, 5)
     self.assertEqual(win.analysis_widget.last_result.total_score, res_90.total_score)
     self.assertEqual(win.interpretation_widget.score_mode_combo.currentData(), BREED_SCORE_MODE_THRESHOLD_90)
     self.assertEqual(win.interpretation_widget._last_result.total_score, res_90.total_score)
     self.assertEqual(win.batch_widget.batch_results[str(img.path)]["score"], res_90.total_score)
     self.assertIn("5 б. от 90%", win.batch_widget.info_label.text())
     self.assertTrue((tmp_home / ".neurowings_calc_prefs.json").exists())
    finally:
     win.close()

    # Повторный запуск MainWindow подхватывает сохранённый выбор
    win2 = MainWindow()
    try:
     self.assertEqual(win2.breed_score_mode, BREED_SCORE_MODE_THRESHOLD_90)
     self.assertEqual(win2.analysis_widget.score_mode_combo.currentData(), BREED_SCORE_MODE_THRESHOLD_90)
     self.assertEqual(win2.interpretation_widget.score_mode_combo.currentData(), BREED_SCORE_MODE_THRESHOLD_90)

     # Обратное переключение из вкладки интерпретации возвращает Excel
     idx_ex = win2.interpretation_widget.score_mode_combo.findData(BREED_SCORE_MODE_EXCEL)
     win2.interpretation_widget.score_mode_combo.setCurrentIndex(idx_ex)
     app.processEvents()
     self.assertEqual(win2.breed_score_mode, BREED_SCORE_MODE_EXCEL)
     self.assertEqual(win2.analysis_widget.score_mode_combo.currentData(), BREED_SCORE_MODE_EXCEL)
    finally:
     win2.close()

 def test_breed_standards_editor_wing_deviation_queen_number_and_pdf_dsa_hi(self):
  """Редактор эталонов пород, подсказка отклонения крыла (HI -0.001), поле № матки и 3-я карта DsA/HI в PDF."""
  from unittest.mock import patch
  import openpyxl
  from neurowings.core import (
   BREEDS,
   BREED_NAMES_RU,
   analyze_colony,
   get_all_breed_entries,
   apply_breed_entries,
   reset_breed_standards_to_defaults,
   load_custom_breed_standards,
   explain_wing_out_of_standard,
  )
  from neurowings.core.pdf_passport import generate_pdf_passport
  from neurowings.ui.analysis_widget import AnalysisWidget
  from neurowings.ui.breed_standards_dialog import BreedStandardsDialog
  from neurowings.ui.graphs_widget import GraphsWidget

  with tempfile.TemporaryDirectory() as t:
   tmp_home = Path(t)
   with patch.object(Path, "home", return_value=tmp_home):
    try:
     # 1. Точная диагностика крыла вне стандарта (как крыло 26 с HI=0.922 при норме 0.923)
     info_w26 = explain_wing_out_of_standard(3.282, 0.712, 0.922, preferred_breed="Carnica")
     self.assertEqual(info_w26["breed_key"], "Carnica")
     self.assertEqual(info_w26["missed_indices"], ["HI"])
     self.assertIn("HI", info_w26["short_reason"])
     self.assertIn("0.922", info_w26["short_reason"])
     self.assertIn("0.923", info_w26["short_reason"])
     self.assertIn("-0.001", info_w26["short_reason"])

     # 2. Редактирование эталонов: добавление своей породы, правка порога и отключение классической
     entries = get_all_breed_entries()
     self.assertEqual(len(entries), 6)
     for e in entries:
      if e["key"] == "Carnica":
       e["hi"] = [0.920, 1.420]
      if e["key"] == "Mellifera":
       e["enabled"] = False
     entries.append({
      "key": "",
      "name_ru": "Бакфаст линия B42",
      "short_ru": "Бакфаст B42",
      "color": "#d6336c",
      "ci": [2.20, 3.40],
      "dsa": [1.00, 7.00],
      "hi": [0.910, 1.150],
      "enabled": True,
      "builtin": False,
     })
     saved = apply_breed_entries(entries, save=True)
     self.assertNotIn("Mellifera", BREEDS)
     self.assertAlmostEqual(BREEDS["Carnica"]["HI"][0], 0.920, places=3)
     custom_keys = [e["key"] for e in saved if not e["builtin"]]
     self.assertEqual(len(custom_keys), 1)
     self.assertIn(custom_keys[0], BREEDS)
     self.assertIn(custom_keys[0], BREED_NAMES_RU)
     self.assertTrue((tmp_home / ".neurowings_breeds.json").exists())

     # Проверяем пересчёт крыла 26 и графиков при отключённой Mellifera (без KeyError!)
     wings_sample = [
      self._make_geometric_wing(2.85 + (i % 4) * 0.05, 4.2 + (i % 3) * 0.3, 1.02)
      for i in range(12)
     ]
     w26 = self._make_geometric_wing(3.282, 0.712, 0.922)
     img = ImageData(
      path=tmp_home / "probe21.aek",
      wings=wings_sample + [w26],
      source_format="aek",
      queen_number="21-2026",
     )
     img.reidentify_all_wings()
     # При пороге Carnica HI=0.920 крыло 26 теперь проходит!
     self.assertTrue(w26.analysis.is_identified)
     self.assertIn("Carnica", w26.analysis.breeds)

     res_custom = analyze_colony(img, reanalyze_wings=False)
     self.assertGreater(res_custom.identified, 0)

     # Проверяем, что GraphsWidget не падает при отключённой классической породе
     gw = GraphsWidget()
     try:
      gw.update_graphs(
       res_custom.ci.values, res_custom.dsa.values, res_custom.hi.values, res_custom.wing_numbers_valid
      )
      app.processEvents()
     finally:
      gw.close()

     # Перезагрузка с диска сохраняет правки
     loaded = load_custom_breed_standards()
     self.assertNotIn("Mellifera", BREEDS)
     self.assertEqual(len(loaded), 7)

     # Сброс к стандартам Карташёва
     reset_breed_standards_to_defaults(save=True)
     self.assertIn("Mellifera", BREEDS)
     self.assertAlmostEqual(BREEDS["Carnica"]["HI"][0], 0.923, places=3)
     self.assertFalse((tmp_home / ".neurowings_breeds.json").exists())

     # 3. После сброса крыло 26 снова вне стандарта -> в AnalysisWidget показана причина + поле № матки + Excel + PDF
     img.reidentify_all_wings()
     self.assertFalse(w26.analysis.is_identified)
     aw = AnalysisWidget()
     try:
      aw.update_statistics(img)
      app.processEvents()
      self.assertEqual(aw.queen_number_edit.text(), "21-2026")
      row_last = aw.results_table.rowCount() - 1
      breed_cell = aw.results_table.item(row_last, 5)
      hi_cell = aw.results_table.item(row_last, 4)
      self.assertIn("HI", breed_cell.text())
      self.assertIn("-0.001", breed_cell.text())
      self.assertTrue(hi_cell.font().bold())
      self.assertIn("0.923", hi_cell.toolTip())

      # Excel содержит строку «Номер матки»
      xlsx_path = tmp_home / "probe21.xlsx"
      aw._do_export(str(xlsx_path))
      wb = openpyxl.load_workbook(xlsx_path)
      ws = wb["Анализ"]
      flat_vals = [str(ws.cell(r, c).value or "") for r in range(1, ws.max_row + 1) for c in range(1, 4)]
      self.assertIn("Номер матки:", flat_vals)
      self.assertIn("21-2026", flat_vals)
     finally:
      aw.close()

     # 4. Диалог редактора эталонов открывается и добавляет строку
     dlg = BreedStandardsDialog()
     try:
      self.assertEqual(dlg.table.rowCount(), 6)
      dlg._on_add_breed()
      self.assertEqual(dlg.table.rowCount(), 7)
     finally:
      dlg.close()

     # 5. PDF-Паспорт с № матки и тремя 2D-картами (включая DsA ↔ HI)
     pdf_path = tmp_home / "probe21_passport.pdf"
     generate_pdf_passport(img, pdf_path, sample_name="Проба 21", queen_number="21-2026")
     self.assertTrue(pdf_path.exists() and pdf_path.stat().st_size > 5000)
    finally:
     reset_breed_standards_to_defaults(save=False)

 def test_p4_style_tergite_color_cbeewing_preset_and_prob_parts(self):
  """Проверка v2.7.2: обратимый стиль точки 4, желтизна тергитов (UI/PDF/Excel/AI/JSON), пресет CBeeWing и 3D-разбивка п.6."""
  from unittest.mock import patch
  import openpyxl
  from PyQt5.QtWidgets import QApplication
  from neurowings.core.constants import TERGITE_COLOR_OPTIONS
  from neurowings.core.calculations import (
   P4_STYLE_BALANCED,
   P4_STYLE_KARTASHOV,
   P4_STYLE_CBEEWING,
   calculate_breed_probability_parts,
  )
  from neurowings.core.breed_standards import (
   CBEEWING_MELLIFERA_BOUNDS,
   get_cbeewing_preset_entries,
   reset_breed_standards_to_defaults,
  )
  from neurowings.core.data_models import ImageData, Wing, WingPoint
  from neurowings.core.colony_analysis import analyze_colony
  from neurowings.core.ai_interpreter import build_colony_ai_payload, build_offline_human_explanation
  from neurowings.core.pdf_passport import generate_pdf_passport
  from neurowings.core.project_io import save_project, load_project
  from neurowings.core.tps_io import save_tps_from_image
  from neurowings.ui.analysis_widget import AnalysisWidget
  from neurowings.ui.breed_standards_dialog import BreedStandardsDialog

  app = QApplication.instance() or QApplication([])
  with tempfile.TemporaryDirectory() as tmp:
   tmp_dir = Path(tmp)
   with patch("pathlib.Path.home", return_value=tmp_dir):
    reset_breed_standards_to_defaults(save=False)
    try:
     # 1. Базовое автоматическое крыло (stage2) + ручное крыло (manual) + эталонное (.tps / gt)
     base_pts = [
      (100.0, 200.0), (740.0, 200.0), (420.0, 230.0), (260.0, 235.0),
      (425.0, 340.0), (510.0, 380.0), (565.0, 375.0), (410.0, 500.0),
     ]
     auto_w = Wing(
      points=[WingPoint(x, y, is_manual=False) for x, y in base_pts],
      points_stage2=[WingPoint(x, y, is_manual=False) for x, y in base_pts],
      point_sources=["stage2"] * 8,
     )
     manual_w = Wing(
      points=[WingPoint(x, y, is_manual=True) for x, y in base_pts],
      point_sources=["manual"] * 8,
     )
     gt_w = Wing(
      points=[WingPoint(x, y, is_manual=False) for x, y in base_pts],
      points_gt=[WingPoint(x, y, is_manual=False) for x, y in base_pts],
      point_sources=["gt"] * 8,
     )
     img = ImageData(
      path=tmp_dir / "sample_27.jpg",
      wings=[auto_w, manual_w, gt_w],
      width=1200,
      height=800,
      queen_number="27-SR",
      tergite_color=TERGITE_COLOR_OPTIONS[1][0],
     )
     img.analyze_all_wings()
     hi_bal = auto_w.analysis.HI
     ci_bal = auto_w.analysis.CI
     dsa_bal = auto_w.analysis.DsA
     p4_orig = auto_w.get_active_points()[3]

     # Переключаем на «По осям жилок (Карташёв)» -> сдвигается ТОЛЬКО auto_w, HI падает, CI и DsA неизменны
     changed = img.apply_p4_style_all_wings(P4_STYLE_KARTASHOV)
     self.assertEqual(changed, 1)
     self.assertLess(auto_w.analysis.HI, hi_bal - 0.015)
     self.assertAlmostEqual(auto_w.analysis.CI, ci_bal, places=6)
     self.assertAlmostEqual(auto_w.analysis.DsA, dsa_bal, places=6)
     self.assertEqual(manual_w.get_active_points()[3], base_pts[3])
     self.assertEqual(gt_w.get_active_points()[3], base_pts[3])

     # Переключаем на «CBeeWing (внутренний угол)» -> HI выше balanced
     img.apply_p4_style_all_wings(P4_STYLE_CBEEWING)
     self.assertGreater(auto_w.analysis.HI, hi_bal + 0.010)

     # Возвращаем «Стандарт NeuroWings (баланс)» -> точный возврат в исходную точку P4 без дрейфа
     img.apply_p4_style_all_wings(P4_STYLE_BALANCED)
     p4_back = auto_w.get_active_points()[3]
     self.assertAlmostEqual(p4_back[0], p4_orig[0], places=6)
     self.assertAlmostEqual(p4_back[1], p4_orig[1], places=6)

     # 2. Сохранение и загрузка queen_number, tergite_color, p4_balanced_anchor в .nw.json
     tps_path = tmp_dir / "sample_27.tps"
     save_tps_from_image(img, tps_path)
     save_project(img, tps_path)
     img2 = ImageData(path=tmp_dir / "sample_27.jpg", width=1200, height=800)
     self.assertTrue(load_project(img2, tps_path))
     self.assertEqual(img2.queen_number, "27-SR")
     self.assertEqual(img2.tergite_color, TERGITE_COLOR_OPTIONS[1][0])
     self.assertIsNotNone(img2.wings[0].p4_balanced_anchor)

     # 3. Пресет CBeeWing в эталонах пород и диалоге BreedStandardsDialog
     preset = get_cbeewing_preset_entries()
     mell_entry = next(e for e in preset if e["key"] == "Mellifera")
     self.assertEqual(mell_entry["ci"], CBEEWING_MELLIFERA_BOUNDS["ci"])
     self.assertEqual(mell_entry["dsa"], CBEEWING_MELLIFERA_BOUNDS["dsa"])
     self.assertEqual(mell_entry["hi"], CBEEWING_MELLIFERA_BOUNDS["hi"])
     dlg = BreedStandardsDialog()
     try:
      dlg._on_apply_cbeewing_preset()
      collected = dlg._collect_entries_from_table()
      mell_c = next(e for e in collected if e["key"] == "Mellifera")
      self.assertAlmostEqual(mell_c["ci"][1], 1.90, places=2)
     finally:
      dlg.close()

     # 4. 3D-разбивка вероятности п.6 + UI AnalysisWidget (tergite_color, p4_style, Excel, PDF, AI)
     parts = calculate_breed_probability_parts([1.6, 1.7, 1.8], [-3.0, -2.0, -1.0], [0.80, 0.85, 0.90], "Mellifera")
     self.assertAlmostEqual(parts["ci"] * parts["dsa"] * parts["hi"], parts["total"], places=9)
     res = analyze_colony(img, reanalyze_wings=False)
     self.assertIn("ci", res.breed_prob_parts)

     payload = build_colony_ai_payload(res, img.wings, sample_name="27", tergite_color=img.tergite_color)
     self.assertEqual(payload["tergite_color"], img.tergite_color)
     self.assertIn("ci_pct", payload["breed_prob_parts"])
     off_html = build_offline_human_explanation(res, img.wings, tergite_color=img.tergite_color)
     self.assertIn("Окрас брюшка (желтизна тергитов)", off_html)
     self.assertIn("Важно помнить на пасеке", off_html)

     aw = AnalysisWidget()
     try:
      aw.update_statistics(img)
      app.processEvents()
      self.assertEqual(aw.get_tergite_color(), img.tergite_color)
      xlsx_path = tmp_dir / "sample_27.xlsx"
      aw._do_export(str(xlsx_path))
      wb = openpyxl.load_workbook(xlsx_path)
      ws = wb["Анализ"]
      flat = [str(ws.cell(r, c).value or "") for r in range(1, ws.max_row + 1) for c in range(1, 5)]
      self.assertIn("Окрас брюшка (тергиты):", flat)
      self.assertIn(img.tergite_color, flat)
     finally:
      aw.close()

     pdf_path = tmp_dir / "sample_27_passport.pdf"
     generate_pdf_passport(
      img,
      pdf_path,
      sample_name="27 (бывшая 25)",
      queen_number="27-SR",
      tergite_color=img.tergite_color,
      p4_style=P4_STYLE_KARTASHOV,
     )
     self.assertTrue(pdf_path.exists() and pdf_path.stat().st_size > 8000)
     pdf_bytes = pdf_path.read_bytes()
     self.assertTrue(pdf_bytes.startswith(b"%PDF"))
     self.assertGreaterEqual(pdf_bytes.count(b"/Type /Page\n") + pdf_bytes.count(b"/Type /Page "), 2)
    finally:
     reset_breed_standards_to_defaults(save=False)

 def test_v273_p4_standards_refresh_wings_checkbox_mating_sync_and_logs(self):
  """Проверка v2.7.3: _on_p4_style_changed и _show_breed_standards без AttributeError, галочка wings_table, синхронизация mating_mode и логи."""
  from unittest.mock import patch
  from PyQt5.QtCore import Qt
  from PyQt5.QtWidgets import QApplication, QDialog
  from neurowings.core.calculations import P4_STYLE_KARTASHOV
  from neurowings.core.data_models import ImageData, Wing, WingPoint
  from neurowings.ui.main_window import MainWindow
  from neurowings.ui.breed_standards_dialog import BreedStandardsDialog

  # 1. Статическая проверка: в main_window.py нет вызовов несуществующего _update_wings_list
  mw_src = (Path(__file__).resolve().parent.parent / "neurowings" / "ui" / "main_window.py").read_text(encoding="utf-8")
  self.assertNotIn("_update_wings_list", mw_src)

  app = QApplication.instance() or QApplication([])
  with tempfile.TemporaryDirectory() as tmp:
   tmp_dir = Path(tmp)
   img_path = tmp_dir / "sample_v273.jpg"
   img_path.write_bytes(b"fake")
   base_pts = [
    (100.0, 200.0), (740.0, 200.0), (420.0, 230.0), (260.0, 235.0),
    (425.0, 340.0), (510.0, 380.0), (565.0, 375.0), (410.0, 500.0),
   ]
   wings = [
    Wing(
     points=[WingPoint(x + i * 5.0, y, is_manual=False) for x, y in base_pts],
     points_stage2=[WingPoint(x + i * 5.0, y, is_manual=False) for x, y in base_pts],
     point_sources=["stage2"] * 8,
    )
    for i in range(4)
   ]
   img = ImageData(path=img_path, width=1200, height=800, wings=wings, is_processed=True)
   img.analyze_all_wings()

   with patch("pathlib.Path.home", return_value=tmp_dir), \
        patch.object(MainWindow, "_load_models", lambda _self: None), \
        patch.object(MainWindow, "_check_for_updates", lambda _self, *a, **kw: None):
    win = MainWindow()
    try:
     win.images = {str(img_path): img}
     win.current_image = img
     win._update_display()
     win._update_analysis_widget()
     win._update_interpretation_widgets()
     app.processEvents()

     # 2. _on_p4_style_changed не падает и сразу обновляет обе вкладки и таблицу крыльев
     hi_before = img.wings[0].analysis.HI
     win._on_p4_style_changed(P4_STYLE_KARTASHOV)
     app.processEvents()
     self.assertLess(img.wings[0].analysis.HI, hi_before - 0.01)
     self.assertEqual(win.analysis_widget.last_result.total, 4)
     self.assertEqual(win.interpretation_widget._last_result.total, 4)

     # 3. _show_breed_standards не падает при принятии изменений
     with patch.object(BreedStandardsDialog, "exec_", return_value=QDialog.Accepted), \
          patch.object(BreedStandardsDialog, "did_change", property(lambda _s: True)):
      win._show_breed_standards()
      app.processEvents()
     self.assertEqual(win.wings_table.rowCount(), 4)

     # 4. Ячейки wings_table не редактируемы, а снятие галочки сразу исключает крыло без пересборки таблицы
     for col in range(4):
      it = win.wings_table.item(0, col)
      self.assertIsNotNone(it)
      self.assertFalse(bool(it.flags() & Qt.ItemIsEditable))
     win.wings_table.item(0, 0).setCheckState(Qt.Unchecked)
     app.processEvents()
     self.assertFalse(img.wings[0].is_enabled)
     self.assertEqual(win.wings_table.item(0, 3).text(), "⏸")
     self.assertEqual(win.analysis_widget.last_result.total, 3)
     self.assertEqual(win.interpretation_widget._last_result.total, 3)

     # 5. Синхронизация mating_mode между InterpretationWidget и AnalysisWidget
     idx_free = win.interpretation_widget.mating_combo.findData("free_mated")
     self.assertGreaterEqual(idx_free, 0)
     win.interpretation_widget.mating_combo.setCurrentIndex(idx_free)
     app.processEvents()
     self.assertEqual(win.mating_mode, "free_mated")
     self.assertEqual(win.analysis_widget.mating_mode, "free_mated")
     self.assertEqual(
      win.analysis_widget.last_result.total_score,
      win.interpretation_widget._last_result.total_score,
     )

     # 6. Папка с журналом и пункт меню Справка
     logs_dir = win._get_logs_dir()
     self.assertEqual(logs_dir.name, "NeuroWings")
     help_actions = [
      a.text()
      for m in win.menuBar().actions()
      if m.menu() is not None
      for a in m.menu().actions()
     ]
     self.assertTrue(any("журнал" in t.lower() for t in help_actions))
    finally:
     win.close()

 def test_v274_zero_silent_overwrite_tpsdig2_folder_memory_and_fresh_reprocess(self):
  """Проверка v2.7.4: Zero Silent Overwrite для TPSDig2 (SHA-256), память папки после перезапуска во всех диалогах и кнопка 'Распознать с нуля'."""
  import hashlib
  from unittest.mock import patch
  from PIL import Image
  from PyQt5.QtCore import Qt
  from PyQt5.QtWidgets import QApplication, QFileDialog, QMessageBox
  from neurowings.core.calculations import P4_STYLE_KARTASHOV
  from neurowings.core.data_models import ImageData, Wing, WingPoint
  from neurowings.core.tps_io import save_tps_from_image, load_tps_into_image
  from neurowings.ui.main_window import MainWindow

  app = QApplication.instance() or QApplication([])
  fixture_tps = Path(__file__).resolve().parent / "fixtures" / "tpsdig2_manual_sample.tps"
  self.assertTrue(fixture_tps.exists())
  orig_bytes = fixture_tps.read_bytes()
  orig_sha = hashlib.sha256(orig_bytes).hexdigest()

  with tempfile.TemporaryDirectory() as tmp:
   tmp_dir = Path(tmp)
   home_dir = tmp_dir / "fake_home"
   home_dir.mkdir()
   work_dir1 = tmp_dir / "apiary_folder_1"
   work_dir2 = tmp_dir / "apiary_folder_2"
   work_dir1.mkdir()
   work_dir2.mkdir()

   img_p = work_dir1 / "sample_tpsdig2.jpg"
   tps_p = work_dir1 / "sample_tpsdig2.tps"
   img2_p = work_dir1 / "second_scan.jpg"
   Image.new("RGB", (3000, 4000), color=(245, 245, 245)).save(img_p)
   Image.new("RGB", (1200, 800), color=(240, 240, 240)).save(img2_p)
   tps_p.write_bytes(orig_bytes)

   with patch("pathlib.Path.home", return_value=home_dir), \
        patch.object(MainWindow, "_load_models", lambda _self: None), \
        patch.object(MainWindow, "_check_for_updates", lambda _self, *a, **kw: None):

    # 1. Открываем папку с эталонным файлом TPSDig2 -> Zero Silent Overwrite (SHA-256 1:1!)
    win1 = MainWindow()
    try:
     with patch.object(QFileDialog, "getExistingDirectory", return_value=str(work_dir1)) as mock_dir:
      win1._open_folder()
      app.processEvents()
      self.assertEqual(mock_dir.call_count, 1)

     # Файл TPSDig2 на диске НЕ изменился ни на 1 байт и .nw.json не создался!
     self.assertEqual(hashlib.sha256(tps_p.read_bytes()).hexdigest(), orig_sha)
     self.assertFalse(tps_p.with_suffix(".nw.json").exists())
     self.assertTrue(win1.current_image.is_external_tps)
     self.assertEqual(len(win1.current_image.wings), 2)
     self.assertEqual(win1.current_image.tps_decimal_sep, ".")
     # Баннер защиты внешнего .tps видим
     self.assertTrue(hasattr(win1, "tps_source_banner"))
     self.assertTrue(win1.tps_source_banner.isVisibleTo(win1))

     # Переключение P4 и снятие галочки НЕ портят чужой TPSDig2 на диске!
     win1._on_p4_style_changed(P4_STYLE_KARTASHOV)
     win1.wings_table.item(0, 0).setCheckState(Qt.Unchecked)
     app.processEvents()
     self.assertEqual(hashlib.sha256(tps_p.read_bytes()).hexdigest(), orig_sha)

     # 2. Старые точки остаются до получения новых. Исходный .tps на диске не меняется.
     called_reprocess = []
     def _fake_process(paths, **kw):
      called_reprocess.append((list(paths), kw))
     with patch.object(win1, "_process_images", side_effect=_fake_process):
      win1._reprocess_from_scratch()
      app.processEvents()
     self.assertEqual(len(called_reprocess), 1)
     self.assertFalse(win1.current_image.ignore_external_tps)
     self.assertEqual(len(win1.current_image.wings), 2)
     replacement = Wing(points=win1.current_image.wings[0].points.copy())
     win1._on_finished({str(img_p): [replacement]})
     self.assertEqual(len(win1.current_image.wings), 1)
     self.assertTrue(win1.current_image.ignore_external_tps)
     self.assertEqual(hashlib.sha256(tps_p.read_bytes()).hexdigest(), orig_sha)

     # Возврат к ручному .tps после подтверждения восстанавливает 2 крыла и сохраняет SHA-256
     with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
      win1._reload_from_tps()
     app.processEvents()
     self.assertFalse(win1.current_image.ignore_external_tps)
     self.assertEqual(len(win1.current_image.wings), 2)
     self.assertEqual(hashlib.sha256(tps_p.read_bytes()).hexdigest(), orig_sha)

     # Явное сохранение поверх внешнего TPSDig2 создаёт .bak с точным SHA-256 и сохраняет формат с точками и SCALE=
     save_tps_from_image(win1.current_image, tps_p, create_backup=True)
     bak_p = tps_p.with_name(tps_p.name + ".bak")
     self.assertTrue(bak_p.exists())
     self.assertEqual(hashlib.sha256(bak_p.read_bytes()).hexdigest(), orig_sha)
     saved_txt = tps_p.read_text(encoding="cp1251")
     self.assertIn(".00000", saved_txt)
     self.assertNotIn(",00000", saved_txt)
     self.assertIn("SCALE=0.00529", saved_txt)
     self.assertIn("COMMENT=TPSDig2 manual reference", saved_txt)
    finally:
     win1.close()

    # 3. Холодный перезапуск -> память последней папки работает в Открыть, Папка и Импорт .aek!
    win2 = MainWindow()
    try:
     self.assertEqual(win2.current_folder, work_dir1)

     with patch.object(QFileDialog, "getOpenFileNames", return_value=([], "")) as mock_open:
      win2._open_files()
      self.assertEqual(Path(mock_open.call_args[0][2]), work_dir1)

     with patch.object(QFileDialog, "getExistingDirectory", return_value="") as mock_dir2:
      win2._open_folder()
      self.assertEqual(Path(mock_dir2.call_args[0][2]), work_dir1)

     with patch.object(QFileDialog, "getOpenFileName", return_value=("", "")) as mock_aek:
      win2._import_aek_action()
      self.assertEqual(Path(mock_aek.call_args[0][2]), work_dir1)

     # Меняем папку через _open_files на work_dir2 -> закрываем -> проверяем на win3
     img_w2 = work_dir2 / "other.jpg"
     Image.new("RGB", (400, 300), color=(230, 230, 230)).save(img_w2)
     with patch.object(QFileDialog, "getOpenFileNames", return_value=([str(img_w2)], "")):
      win2._open_files()
      app.processEvents()
     self.assertEqual(win2.current_folder, work_dir2)
    finally:
     win2.close()

    win3 = MainWindow()
    try:
     self.assertEqual(win3.current_folder, work_dir2)
     with patch.object(QFileDialog, "getOpenFileNames", return_value=([], "")) as mock_open3:
      win3._open_files()
      self.assertEqual(Path(mock_open3.call_args[0][2]), work_dir2)
    finally:
     win3.close()

if __name__=='__main__':
 unittest.main()
