#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NeuroWings - Масштабируемый графический вид (v2.2.0)
"""

from PyQt5.QtWidgets import (
    QGraphicsView, QGraphicsRectItem, QMenu, QToolButton, QWidget
)
from PyQt5.QtCore import Qt, pyqtSignal, QPoint, QRectF, QEvent
from PyQt5.QtGui import QPainter, QPen, QBrush, QColor, QCursor, QPixmap

from ..core.data_models import EditMode
from .graphics_items import PointItem, BBoxItem, SplitRegionItem, SplitResizeHandle


def _make_crosshair_cursor(color: QColor, size: int = 25, thickness: int = 2) -> QCursor:
    """Создать яркий курсор-перекрестие с тёмной обводкой и открытым центром для точного прицеливания."""
    pm = QPixmap(size, size)
    pm.fill(Qt.transparent)
    from PyQt5.QtGui import QPainter as _P
    p = _P(pm)
    p.setRenderHint(_P.Antialiasing, False)
    mid = size // 2
    gap = 4  # прозрачное окошко радиусом 4 px в центре, чтобы не перекрывать узелок жилки

    # Тёмная обводка (чёрная, толще на 2 px)
    outline = QPen(QColor(0, 0, 0), thickness + 2)
    outline.setCapStyle(Qt.FlatCap)
    p.setPen(outline)
    p.drawLine(mid, 0, mid, mid - gap)        # верх
    p.drawLine(mid, mid + gap, mid, size - 1)  # низ
    p.drawLine(0, mid, mid - gap, mid)        # лево
    p.drawLine(mid + gap, mid, size - 1, mid)  # право

    # Яркий цвет
    bright = QPen(color, thickness)
    bright.setCapStyle(Qt.FlatCap)
    p.setPen(bright)
    p.drawLine(mid, 0, mid, mid - gap)
    p.drawLine(mid, mid + gap, mid, size - 1)
    p.drawLine(0, mid, mid - gap, mid)
    p.drawLine(mid + gap, mid, size - 1, mid)

    p.end()
    return QCursor(pm, mid, mid)


# Кэшируем курсоры, чтобы не создавать заново каждый раз
_CURSOR_EDIT = None
_CURSOR_ADD = None
_CURSOR_BBOX = None
_CURSOR_SPLIT = None


def _get_cached_cursors():
    """Ленивая инициализация курсоров (QPixmap нельзя до QApplication)."""
    global _CURSOR_EDIT, _CURSOR_ADD, _CURSOR_BBOX
    if _CURSOR_EDIT is None:
        _CURSOR_EDIT = _make_crosshair_cursor(QColor(0, 255, 255), 25, 2)    # голубой
        _CURSOR_ADD = _make_crosshair_cursor(QColor(255, 255, 0), 25, 2)     # жёлтый
        _CURSOR_BBOX = _make_crosshair_cursor(QColor(0, 255, 100), 25, 2)    # зелёный
    return _CURSOR_EDIT, _CURSOR_ADD, _CURSOR_BBOX


def _get_split_cursor():
    """Ленивая инициализация курсора для режима Ножницы (разбиение скана на семьи)."""
    global _CURSOR_SPLIT
    if _CURSOR_SPLIT is None:
        _CURSOR_SPLIT = _make_crosshair_cursor(QColor(0, 180, 255), 25, 2)
    return _CURSOR_SPLIT


def _find_split_region_item(item):
    """Подняться по parentItem() и вернуть SplitRegionItem (для самой области, ручек и подписи)."""
    cur = item
    while cur is not None:
        if isinstance(cur, SplitRegionItem):
            return cur
        cur = cur.parentItem()
    return None


class ZoomableGraphicsView(QGraphicsView):
    """Масштабируемый вид с поддержкой редактирования и перетаскивания точек в режиме просмотра"""

    point_clicked = pyqtSignal(int, int, int)
    point_deleted = pyqtSignal(int, int)
    scene_clicked = pyqtSignal(float, float)
    point_moved = pyqtSignal(int, int, float, float)
    bbox_created = pyqtSignal(float, float, float, float)
    bbox_changed = pyqtSignal(int, float, float, float, float)
    bbox_deleted = pyqtSignal(int)
    point_delete_requested = pyqtSignal(int, int)
    bbox_delete_requested = pyqtSignal(int)
    wing_reset_requested = pyqtSignal(int)
    bbox_recognize_requested = pyqtSignal(int)
    split_region_created = pyqtSignal(float, float, float, float)
    split_region_changed = pyqtSignal(int, float, float, float, float)
    split_region_delete_requested = pyqtSignal(int)
    split_region_rename_requested = pyqtSignal(int)

    def __init__(self, scene, parent=None):
        super().__init__(scene, parent)
        self.setRenderHint(QPainter.Antialiasing)
        self.setRenderHint(QPainter.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorUnderMouse)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOn)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOn)
        self.setMouseTracking(True)
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(self._show_context_menu)
        self._add_scroll_buttons()
        self._position_scroll_buttons()

        self._fit_mode = True
        self._zoom = self.transform().m11()
        self._dragging_point = None
        self._drag_start_pos = None
        self.edit_mode = EditMode.VIEW

        self._bbox_start = None
        self._bbox_rect = None
        self._last_mouse_pos = None
        if self.scene() is not None:
            self.scene().sceneRectChanged.connect(lambda _: self._sync_minimap())

    def _is_split_mode(self) -> bool:
        split_mode = getattr(EditMode, "SPLIT", None)
        return split_mode is not None and getattr(self, "edit_mode", None) == split_mode

    def _create_draft_rect(self, is_split: bool) -> QGraphicsRectItem:
        rect_item = QGraphicsRectItem()
        if is_split:
            pen = QPen(QColor(0, 145, 234), 3, Qt.DashLine)
            pen.setCosmetic(True)
            rect_item.setPen(pen)
            rect_item.setBrush(QBrush(QColor(0, 145, 234, 35)))
            rect_item.setZValue(255)
        else:
            rect_item.setPen(QPen(QColor(0, 255, 0), 2, Qt.DashLine))
            rect_item.setBrush(QBrush(QColor(0, 255, 0, 30)))
        return rect_item

    def _find_split_region_at(self, pos):
        """Найти видимую SplitRegionItem под экранной точкой pos среди всех элементов сверху вниз."""
        for it in self.items(pos):
            split_item = _find_split_region_item(it)
            if split_item is not None and split_item.isVisible():
                return split_item
        return None

    def cancel_drawing(self):
        """Безопасно отменить текущее рисование рамки/области и перетаскивание точки."""
        rect_item = self._bbox_rect
        self._bbox_rect = None
        self._bbox_start = None
        self._dragging_point = None
        self._drag_start_pos = None
        if rect_item is not None:
            try:
                scene = self.scene()
                if scene is not None and rect_item.scene() == scene:
                    scene.removeItem(rect_item)
            except RuntimeError:
                pass

    def _find_context_target(self, pos):
        """Найти приоритетный элемент под экранной точкой pos для контекстного меню.

        Приоритет:
        1) PointItem с source_type == 'temp_add' (временные точки режима ADD);
        2) обычный PointItem с global_idx >= 0;
        3) SplitRegionItem (в режиме EditMode.SPLIT);
        4) BBoxItem.
        """
        raw_items = self.items(pos)
        temp_point = None
        normal_point = None
        split_item = None
        bbox_item = None
        is_split = self._is_split_mode()

        for raw in raw_items:
            if raw is None:
                continue

            pt = None
            if isinstance(raw, PointItem):
                pt = raw
            elif isinstance(raw.parentItem(), PointItem):
                pt = raw.parentItem()

            if pt is not None and pt.isVisible():
                if getattr(pt, 'source_type', '') == 'temp_add':
                    if temp_point is None:
                        temp_point = pt
                elif pt.global_idx >= 0:
                    if normal_point is None:
                        normal_point = pt

            if is_split and split_item is None:
                sp = _find_split_region_item(raw)
                if sp is not None and sp.isVisible():
                    split_item = sp

            if bbox_item is None:
                bb = None
                if isinstance(raw, BBoxItem):
                    bb = raw
                elif isinstance(raw.parentItem(), BBoxItem):
                    bb = raw.parentItem()
                if bb is not None and bb.isVisible():
                    bbox_item = bb

        if temp_point is not None:
            return temp_point
        if normal_point is not None:
            return normal_point
        if split_item is not None:
            return split_item
        if bbox_item is not None:
            return bbox_item
        return None

    def _show_context_menu(self, pos):
        """Показать контекстное меню с приоритетом временных точек temp_add."""
        item = self._find_context_target(pos)
        if item is None:
            return

        menu = QMenu(self)

        if isinstance(item, PointItem) and getattr(item, 'source_type', '') == 'temp_add':
            wing_idx = item.wing_idx
            point_idx = item.point_idx
            act_delete = menu.addAction(f"🗑 Удалить поставленную точку №{point_idx + 1}")
            act_delete.triggered.connect(
                lambda _checked=False, w=wing_idx, p=point_idx: self.point_delete_requested.emit(w, p)
            )
            menu.addSeparator()
            act_cancel = menu.addAction("❌ Отменить добавление нового крыла")
            act_cancel.triggered.connect(
                lambda _checked=False, w=wing_idx: self.bbox_delete_requested.emit(w)
            )
        elif isinstance(item, PointItem) and item.global_idx >= 0:
            wing_idx = item.wing_idx
            point_idx = item.point_idx
            act_reset = menu.addAction(f"🔄 Сбросить точки крыла №{wing_idx + 1} (к нейросети/TPS)")
            act_reset.triggered.connect(
                lambda _checked=False, w=wing_idx: self.wing_reset_requested.emit(w)
            )
            menu.addSeparator()
            act_delete = menu.addAction(f"🗑 Удалить точку №{point_idx + 1}")
            act_delete.triggered.connect(
                lambda _checked=False, w=wing_idx, p=point_idx: self.point_delete_requested.emit(w, p)
            )
            act_del_wing = menu.addAction(f"🗑 Удалить всё крыло №{wing_idx + 1}")
            act_del_wing.triggered.connect(
                lambda _checked=False, w=wing_idx: self.bbox_delete_requested.emit(w)
            )
        elif isinstance(item, SplitRegionItem):
            idx = item.region_idx
            act_rename = menu.addAction(f"✏ Переименовать семью (область №{idx + 1})...")
            act_rename.triggered.connect(
                lambda _checked=False, r=idx: self.split_region_rename_requested.emit(r)
            )
            menu.addSeparator()
            act_delete = menu.addAction(f"🗑 Удалить область №{idx + 1}")
            act_delete.triggered.connect(
                lambda _checked=False, r=idx: self.split_region_delete_requested.emit(r)
            )
        elif isinstance(item, BBoxItem):
            wing_idx = item.wing_idx
            act_rec = menu.addAction(f"⚡ Распознать 8 точек в рамке (Крыло №{wing_idx + 1})")
            act_rec.triggered.connect(
                lambda _checked=False, w=wing_idx: self.bbox_recognize_requested.emit(w)
            )
            menu.addSeparator()
            act_delete = menu.addAction("🗑 Удалить рамку и крыло")
            act_delete.triggered.connect(
                lambda _checked=False, w=wing_idx: self.bbox_delete_requested.emit(w)
            )
        else:
            return

        menu.exec_(self.mapToGlobal(pos))

    def set_edit_mode(self, mode: EditMode):
        """Установить режим редактирования с яркими контрастными курсорами"""
        self.cancel_drawing()

        self.edit_mode = mode
        cur_edit, cur_add, cur_bbox = _get_cached_cursors()
        split_mode = getattr(EditMode, "SPLIT", None)
        if mode == EditMode.VIEW:
            self.setDragMode(QGraphicsView.ScrollHandDrag)
            self.setCursor(Qt.OpenHandCursor)
            self.viewport().setCursor(Qt.OpenHandCursor)
        elif mode == EditMode.EDIT:
            self.setDragMode(QGraphicsView.NoDrag)
            self.setCursor(cur_edit)
            self.viewport().setCursor(cur_edit)
        elif mode == EditMode.ADD:
            self.setDragMode(QGraphicsView.NoDrag)
            self.setCursor(cur_add)
            self.viewport().setCursor(cur_add)
        elif mode == EditMode.BBOX:
            self.setDragMode(QGraphicsView.NoDrag)
            self.setCursor(cur_bbox)
            self.viewport().setCursor(cur_bbox)
        elif split_mode is not None and mode == split_mode:
            cur_split = _get_split_cursor()
            self.setDragMode(QGraphicsView.NoDrag)
            self.setCursor(cur_split)
            self.viewport().setCursor(cur_split)

    def _add_scroll_buttons(self):
        self.btn_up = QToolButton(self)
        self.btn_up.setText("▲")
        self.btn_up.setFixedSize(18, 18)
        self.btn_up.clicked.connect(lambda: self._nudge(0, -50))
        self.btn_up.setAutoRaise(True)

        self.btn_down = QToolButton(self)
        self.btn_down.setText("▼")
        self.btn_down.setFixedSize(18, 18)
        self.btn_down.clicked.connect(lambda: self._nudge(0, 50))
        self.btn_down.setAutoRaise(True)

        self.btn_left = QToolButton(self)
        self.btn_left.setText("◀")
        self.btn_left.setFixedSize(18, 18)
        self.btn_left.clicked.connect(lambda: self._nudge(-50, 0))
        self.btn_left.setAutoRaise(True)

        self.btn_right = QToolButton(self)
        self.btn_right.setText("▶")
        self.btn_right.setFixedSize(18, 18)
        self.btn_right.clicked.connect(lambda: self._nudge(50, 0))
        self.btn_right.setAutoRaise(True)

        for btn in (self.btn_up, self.btn_down, self.btn_left, self.btn_right):
            btn.show()

    # resizeEvent определён ниже вместе с миникартой

    def _position_scroll_buttons(self):
        margin = 2
        sb_v = self.verticalScrollBar()
        sb_h = self.horizontalScrollBar()
        x_v = self.viewport().width() + sb_v.width() - self.btn_up.width() - margin
        mid_y = self.viewport().height() // 2
        self.btn_up.move(x_v, mid_y - self.btn_up.height() - margin)
        self.btn_down.move(x_v, mid_y + margin)
        self.btn_up.raise_()
        self.btn_down.raise_()
        y_h = self.viewport().height() + sb_h.height() - self.btn_left.height() - margin
        mid_x = self.viewport().width() // 2
        self.btn_left.move(mid_x - self.btn_left.width() - margin, y_h)
        self.btn_right.move(mid_x + margin, y_h)
        self.btn_left.raise_()
        self.btn_right.raise_()

    def _nudge(self, dx, dy):
        self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() + dx)
        self.verticalScrollBar().setValue(self.verticalScrollBar().value() + dy)

    def scale(self, sx: float, sy: float):
        super().scale(sx, sy)
        self._sync_minimap()

    def resetTransform(self):
        super().resetTransform()
        self._sync_minimap()

    def wheelEvent(self, event):
        self._fit_mode = False
        factor = 1.25
        if event.angleDelta().y() > 0:
            if self._zoom < 50:
                self.scale(factor, factor)
                self._zoom *= factor
        else:
            if self._zoom > 0.05:
                self.scale(1 / factor, 1 / factor)
                self._zoom /= factor
        self._sync_minimap()

    def _current_cursor_viewport_pos(self) -> QPoint:
        if self._last_mouse_pos is not None:
            return self._last_mouse_pos
        return self.viewport().mapFromGlobal(QCursor.pos())

    def trigger_keyboard_place(self) -> bool:
        """Выполнить клавиатурный клик под курсором (Space/Enter) в режимах ADD, BBOX и SPLIT."""
        if self.edit_mode == EditMode.ADD:
            cursor_pos = self._current_cursor_viewport_pos()
            scene_pos = self.mapToScene(cursor_pos)
            self.scene_clicked.emit(scene_pos.x(), scene_pos.y())
            return True

        if self.edit_mode == EditMode.BBOX or self._is_split_mode():
            is_split = self._is_split_mode()
            cursor_pos = self._current_cursor_viewport_pos()
            scene_pos = self.mapToScene(cursor_pos)
            scene = self.scene()
            if scene is None:
                self.cancel_drawing()
                return True

            if self._bbox_start is None:
                self.cancel_drawing()
                self._bbox_start = scene_pos
                self._bbox_rect = self._create_draft_rect(is_split)
                scene.addItem(self._bbox_rect)
            elif self._bbox_rect is not None:
                rect_item = self._bbox_rect
                start_pos = self._bbox_start
                self._bbox_start = None
                self._bbox_rect = None
                rect = None
                try:
                    if rect_item.scene() != scene:
                        raise RuntimeError("draft rect no longer in scene")
                    x1 = min(start_pos.x(), scene_pos.x())
                    y1 = min(start_pos.y(), scene_pos.y())
                    x2 = max(start_pos.x(), scene_pos.x())
                    y2 = max(start_pos.y(), scene_pos.y())
                    rect_item.setRect(x1, y1, x2 - x1, y2 - y1)
                    rect = rect_item.rect()
                    scene.removeItem(rect_item)
                except RuntimeError:
                    rect = None

                if rect is not None:
                    min_size = 15 if is_split else 10
                    if rect.width() > min_size and rect.height() > min_size:
                        if is_split:
                            self.split_region_created.emit(
                                rect.x(), rect.y(),
                                rect.x() + rect.width(),
                                rect.y() + rect.height()
                            )
                        else:
                            self.bbox_created.emit(
                                rect.x(), rect.y(),
                                rect.x() + rect.width(),
                                rect.y() + rect.height()
                            )
            else:
                self._bbox_start = None
            return True

        return False

    def _selected_split_region_indices(self):
        """Вернуть отсортированные по убыванию индексы выделенных видимых SplitRegionItem."""
        scene = self.scene()
        if scene is None:
            return []
        indices = set()
        for it in scene.selectedItems():
            sp = _find_split_region_item(it)
            if sp is not None and sp.isVisible():
                indices.add(int(sp.region_idx))
        return sorted(indices, reverse=True)

    def event(self, ev):
        if (
            ev.type() == QEvent.ShortcutOverride
            and self._is_split_mode()
            and ev.key() in (Qt.Key_Delete, Qt.Key_Backspace)
            and self._selected_split_region_indices()
        ):
            ev.accept()
            return True
        return super().event(ev)

    def keyPressEvent(self, event):
        key = event.key()
        speed = 50

        # Delete / Backspace в режиме SPLIT - удалить выделенные области разбиения
        if self._is_split_mode() and key in (Qt.Key_Delete, Qt.Key_Backspace):
            if event.isAutoRepeat():
                event.accept()
                return
            selected_indices = self._selected_split_region_indices()
            if selected_indices:
                for region_idx in selected_indices:
                    self.split_region_delete_requested.emit(region_idx)
                event.accept()
                return

        # Space/Enter = «клик» под курсором (режимы ADD, BBOX и SPLIT)
        if key in (Qt.Key_Space, Qt.Key_Return, Qt.Key_Enter):
            if event.isAutoRepeat():
                return
            if self.trigger_keyboard_place():
                event.accept()
                return

        if key in (Qt.Key_W, Qt.Key_Up):
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - speed)
        elif key in (Qt.Key_S, Qt.Key_Down):
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() + speed)
        elif key in (Qt.Key_A, Qt.Key_Left):
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - speed)
        elif key in (Qt.Key_D, Qt.Key_Right):
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() + speed)
        else:
            super().keyPressEvent(event)

    def mousePressEvent(self, event):
        self._last_mouse_pos = event.pos()
        if event.button() == Qt.LeftButton:
            scene_pos = self.mapToScene(event.pos())

            if self.edit_mode == EditMode.ADD:
                self.scene_clicked.emit(scene_pos.x(), scene_pos.y())
                return
            elif self.edit_mode == EditMode.BBOX:
                self.cancel_drawing()
                if self.scene() is not None:
                    self._bbox_start = scene_pos
                    self._bbox_rect = self._create_draft_rect(False)
                    self.scene().addItem(self._bbox_rect)
                return
            elif self._is_split_mode():
                if self._find_split_region_at(event.pos()) is not None:
                    super().mousePressEvent(event)
                    return
                self.cancel_drawing()
                if self.scene() is not None:
                    self._bbox_start = scene_pos
                    self._bbox_rect = self._create_draft_rect(True)
                    self.scene().addItem(self._bbox_rect)
                return

            item = self.itemAt(event.pos())
            if item is not None and isinstance(item.parentItem(), PointItem):
                item = item.parentItem()

            if isinstance(item, PointItem) and item.global_idx >= 0:
                self.point_clicked.emit(item.global_idx, item.wing_idx, item.point_idx)

                # Разрешаем перетаскивать точку мышкой как в режиме EDIT, так и прямо в режиме VIEW!
                if self.edit_mode in (EditMode.EDIT, EditMode.VIEW):
                    self._dragging_point = item
                    # Клик по краю маркера выбирает точку, не меняя её координаты.
                    self._drag_start_pos = item.pos()
                return

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        self._last_mouse_pos = event.pos()
        scene_pos = self.mapToScene(event.pos())

        if self._dragging_point is not None:
            try:
                self._dragging_point.setPos(scene_pos)
            except RuntimeError:
                self._dragging_point = None
                self._drag_start_pos = None
            else:
                return

        if self._bbox_start is not None and self._bbox_rect is not None:
            x1 = min(self._bbox_start.x(), scene_pos.x())
            y1 = min(self._bbox_start.y(), scene_pos.y())
            x2 = max(self._bbox_start.x(), scene_pos.x())
            y2 = max(self._bbox_start.y(), scene_pos.y())
            try:
                self._bbox_rect.setRect(x1, y1, x2 - x1, y2 - y1)
            except RuntimeError:
                self._bbox_rect = None
                self._bbox_start = None
            else:
                return

        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._dragging_point is not None:
            try:
                pos = self._dragging_point.pos()
                wing_idx = self._dragging_point.wing_idx
                point_idx = self._dragging_point.point_idx
            except RuntimeError:
                self._dragging_point = None
                self._drag_start_pos = None
                super().mouseReleaseEvent(event)
                return
            start = self._drag_start_pos
            self._dragging_point = None
            self._drag_start_pos = None
            if start is None or abs(pos.x() - start.x()) > 0.01 or abs(pos.y() - start.y()) > 0.01:
                self.point_moved.emit(wing_idx, point_idx, pos.x(), pos.y())
            return

        if self._bbox_start is not None and self._bbox_rect is not None:
            rect_item = self._bbox_rect
            self._bbox_start = None
            self._bbox_rect = None
            rect = None
            try:
                rect = rect_item.rect()
                scene = self.scene()
                if scene is not None and rect_item.scene() == scene:
                    scene.removeItem(rect_item)
            except RuntimeError:
                rect = None
            if rect is not None:
                is_split = self._is_split_mode()
                min_size = 15 if is_split else 10
                if rect.width() > min_size and rect.height() > min_size:
                    if is_split:
                        self.split_region_created.emit(
                            rect.x(), rect.y(),
                            rect.x() + rect.width(),
                            rect.y() + rect.height()
                        )
                    else:
                        self.bbox_created.emit(
                            rect.x(), rect.y(),
                            rect.x() + rect.width(),
                            rect.y() + rect.height()
                        )
            return

        super().mouseReleaseEvent(event)

    def fit_in_view(self):
        """Подогнать вид под содержимое"""
        self._fit_mode = True
        self.fitInView(self.sceneRect(), Qt.KeepAspectRatio)
        self._zoom = self.transform().m11()
        self._sync_minimap()

    # ---- Миникарта (Панорамный обзор) ----

    def _ensure_minimap(self):
        """Создать миникарту при первом использовании."""
        if hasattr(self, '_minimap') and self._minimap is not None:
            return
        self._minimap = MiniMapWidget(self)
        self._minimap.navigation_requested.connect(self._navigate_to)
        self._minimap.show()
        self._position_minimap()

    def _position_minimap(self):
        """Расположить миникарту в правом верхнем углу вьюпорта."""
        if not hasattr(self, '_minimap') or self._minimap is None:
            return
        vp = self.viewport()
        m = self._minimap
        margin = 8
        m.move(max(margin, vp.width() - m.width() - margin), margin)
        m.raise_()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "btn_up"):
            self._position_scroll_buttons()
        if getattr(self, "_fit_mode", False):
            self.fit_in_view()
        self._position_minimap()
        self._sync_minimap()

    def scrollContentsBy(self, dx, dy):
        super().scrollContentsBy(dx, dy)
        self._sync_minimap()

    def _sync_minimap(self):
        """Обновить прямоугольник видимой области на миникарте."""
        if not hasattr(self, '_minimap') or self._minimap is None or self._minimap.isHidden():
            return
        scene_rect = self.sceneRect()
        if scene_rect.isEmpty():
            return
        visible = self.mapToScene(self.viewport().rect()).boundingRect()
        self._minimap.update_viewport_rect(scene_rect, visible)

    def _navigate_to(self, scene_center_x: float, scene_center_y: float):
        """Переместить вид так, чтобы (scene_center_x, scene_center_y) стал центром."""
        from PyQt5.QtCore import QPointF
        self.centerOn(QPointF(scene_center_x, scene_center_y))

    def toggle_minimap(self):
        """Показать/скрыть миникарту."""
        if not hasattr(self, '_minimap') or self._minimap is None:
            self._ensure_minimap()
            self._sync_minimap()
        elif self._minimap.isVisible():
            self._minimap.hide()
        else:
            self._minimap.show()
            self._position_minimap()
            self._sync_minimap()


class MiniMapWidget(QWidget):
    """Маленькая миникарта (панорамный обзор) с перетаскиваемым прямоугольником видимой области."""

    navigation_requested = pyqtSignal(float, float)

    MINIMAP_W = 180
    MINIMAP_H = 130

    def __init__(self, parent=None):
        super().__init__(parent)
        self._parent_view = parent
        self.setFixedSize(self.MINIMAP_W, self.MINIMAP_H)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, False)
        self.setMouseTracking(True)
        self.setCursor(Qt.CrossCursor)

        self._scene_rect = QRectF()
        self._view_rect = QRectF()
        self._dragging = False

    def update_viewport_rect(self, scene_rect: QRectF, visible_rect: QRectF):
        self._scene_rect = scene_rect
        self._view_rect = visible_rect
        self.update()

    def _scene_to_widget(self, sx: float, sy: float):
        """Координаты сцены → координаты виджета."""
        sr = self._scene_rect
        if sr.width() < 1 or sr.height() < 1:
            return 0.0, 0.0
        margin = 4
        w = self.width() - margin * 2
        h = self.height() - margin * 2
        scale = min(w / sr.width(), h / sr.height())
        ow = sr.width() * scale
        oh = sr.height() * scale
        ox = margin + (w - ow) / 2.0
        oy = margin + (h - oh) / 2.0
        return ox + (sx - sr.x()) * scale, oy + (sy - sr.y()) * scale

    def _widget_to_scene(self, wx: float, wy: float):
        """Координаты виджета → координаты сцены."""
        sr = self._scene_rect
        if sr.width() < 1 or sr.height() < 1:
            return sr.center().x(), sr.center().y()
        margin = 4
        w = self.width() - margin * 2
        h = self.height() - margin * 2
        scale = min(w / sr.width(), h / sr.height())
        ow = sr.width() * scale
        oh = sr.height() * scale
        ox = margin + (w - ow) / 2.0
        oy = margin + (h - oh) / 2.0
        return sr.x() + (wx - ox) / scale, sr.y() + (wy - oy) / scale

    def paintEvent(self, event):
        from PyQt5.QtGui import QPainter as _P
        p = _P(self)
        p.setRenderHint(_P.Antialiasing)

        # Полупрозрачный фон
        p.fillRect(self.rect(), QColor(30, 30, 30, 180))

        sr = self._scene_rect
        if sr.width() < 1 or sr.height() < 1:
            p.end()
            return

        # Рамка сцены (светло-серая)
        x1, y1 = self._scene_to_widget(sr.x(), sr.y())
        x2, y2 = self._scene_to_widget(sr.x() + sr.width(), sr.y() + sr.height())
        p.setPen(QPen(QColor(100, 100, 100), 1))
        p.drawRect(QRectF(x1, y1, x2 - x1, y2 - y1))

        # Контуры крыльев (BBoxItem) и областей семей (SplitRegionItem) на скане
        if self._parent_view is not None and self._parent_view.scene() is not None:
            scene_items = self._parent_view.scene().items()
            p.setPen(QPen(QColor(76, 175, 80, 190), 1))
            p.setBrush(QBrush(QColor(76, 175, 80, 140)))
            for item in scene_items:
                if isinstance(item, BBoxItem):
                    br = item.mapRectToScene(item.rect())
                    bx1, by1 = self._scene_to_widget(br.x(), br.y())
                    bx2, by2 = self._scene_to_widget(br.x() + br.width(), br.y() + br.height())
                    p.drawRect(QRectF(bx1, by1, max(2.0, bx2 - bx1), max(2.0, by2 - by1)))

            p.setPen(QPen(QColor(0, 160, 255, 220), 2))
            p.setBrush(QBrush(QColor(0, 160, 255, 45)))
            for item in scene_items:
                if isinstance(item, SplitRegionItem) and item.isVisible():
                    sr_item = item.mapRectToScene(item.rect())
                    sx1, sy1 = self._scene_to_widget(sr_item.x(), sr_item.y())
                    sx2, sy2 = self._scene_to_widget(sr_item.x() + sr_item.width(), sr_item.y() + sr_item.height())
                    p.drawRect(QRectF(sx1, sy1, max(2.0, sx2 - sx1), max(2.0, sy2 - sy1)))

        # Прямоугольник видимой области (красный, ограниченный рамкой сцены)
        vr = self._view_rect.intersected(sr)
        if vr.isEmpty():
            vr = self._view_rect
        vx1, vy1 = self._scene_to_widget(vr.x(), vr.y())
        vx2, vy2 = self._scene_to_widget(vr.x() + vr.width(), vr.y() + vr.height())
        p.setPen(QPen(QColor(255, 50, 50), 2))
        p.setBrush(QBrush(QColor(255, 50, 50, 40)))
        p.drawRect(QRectF(vx1, vy1, vx2 - vx1, vy2 - vy1))

        # Надпись и подсказка хоткея [M]
        p.setPen(QColor(180, 180, 180))
        from PyQt5.QtGui import QFont as _F
        p.setFont(_F("Arial", 8))
        p.drawText(4, self.height() - 4, "📍 Обзор")
        p.setPen(QColor(180, 180, 180, 140))
        p.drawText(self.width() - 22, self.height() - 4, "[M]")
        p.end()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._dragging = True
            sx, sy = self._widget_to_scene(event.pos().x(), event.pos().y())
            self.navigation_requested.emit(sx, sy)

    def mouseMoveEvent(self, event):
        if self._dragging:
            sx, sy = self._widget_to_scene(event.pos().x(), event.pos().y())
            self.navigation_requested.emit(sx, sy)

    def mouseReleaseEvent(self, event):
        self._dragging = False
