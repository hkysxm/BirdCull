import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import time
from pathlib import Path
from PIL import Image
from PySide6.QtWidgets import QApplication
from birdcull.app import Window, STYLE


def wait(app, window, seconds=15):
    end = time.time()+seconds
    while window.jobs and time.time()<end:
        app.processEvents(); time.sleep(.02)
    app.processEvents()
    assert not window.jobs


def test_import_mark_filter_full_resolution_and_restart(tmp_path):
    app = QApplication.instance() or QApplication([]); app.setStyleSheet(STYLE)
    source=tmp_path/'photos'; source.mkdir()
    for n in range(3): Image.new('RGB', (3200, 2000), (40+n, 80, 90)).save(source/f'{n}.jpg')
    window=Window(tmp_path/'cache'); window.show(); window.import_path(source)
    wait(app, window)
    assert len(window.photos)==3 and window.current is not None
    window.auto_advance.setChecked(False); window.mark('reject')
    assert sum(p.mark=='reject' for p in window.photos)==1
    window.mode='@reject'; window.refresh_groups()
    assert window.film.count()==1 and window.recycle_button.isVisible()
    window.viewer.zoom(2.); wait(app, window)
    assert window.viewer.full and window.viewer.pixmap.pixmap().width()==3200
    assert abs(window.viewer.transform().m11()*window.viewer.devicePixelRatioF()-2.)<.001
    window.mark(''); assert window.film.count()==0
    window.close()


def test_stale_decode_does_not_replace_current_photo(tmp_path):
    app=QApplication.instance() or QApplication([])
    source=tmp_path/'photos'; source.mkdir()
    for n in range(2): Image.new('RGB', (3000+n*100, 2000), (20+n, 70, 80)).save(source/f'{n}.jpg')
    window=Window(tmp_path/'cache'); window.import_path(source); wait(app, window)
    first=window.current.signature
    window.load_full(1.); window.move(1)
    second=window.current.signature; assert first!=second
    wait(app, window)
    assert window.viewer.photo.signature==second and not window.viewer.full
    window.close()


def test_reimport_changed_file_and_extend_manual_group(tmp_path):
    app=QApplication.instance() or QApplication([])
    source=tmp_path/'photos'; source.mkdir()
    path=source/'a.jpg'; Image.new('RGB', (200, 150), 'green').save(path)
    window=Window(tmp_path/'cache'); window.import_path(source); wait(app, window)
    window.current.group='manual-kept'; window.persist()
    Image.new('RGB', (200, 150), 'green').save(source/'b.jpg')
    window.import_path(source); wait(app, window)
    assert {p.group for p in window.photos}=={'manual-kept'}
    old_sig=next(p.signature for p in window.photos if Path(p.path).name=='a.jpg')
    Image.new('RGB', (220, 160), 'blue').save(path)
    window.import_path(source); wait(app, window)
    assert len(window.photos)==2
    assert next(p.signature for p in window.photos if Path(p.path).name=='a.jpg')!=old_sig
    window.close()


def test_import_some_files_and_analyze_exactly_one(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QDialog
    from birdcull.ui.dialogs import AnalyzeConfirmDialog
    app=QApplication.instance() or QApplication([])
    paths=[]
    for n in range(3):
        p=tmp_path/f'{n}.jpg';Image.new('RGB',(400,300),'green').save(p);paths.append(p)
    window=Window(tmp_path/'cache');window.import_paths([paths[0],paths[2]])
    wait(app,window)
    assert {p.path for p in window.photos}=={str(paths[0]),str(paths[2])}
    called=[]
    class Engine:
        device='fake'
        def analyze(self, photo): called.append(photo.path)
    window.engine=Engine()
    monkeypatch.setattr(AnalyzeConfirmDialog,'exec',lambda self:QDialog.DialogCode.Accepted)
    window.film.setCurrentRow(0)
    selected=window.current.path
    window.analyze();wait(app,window)
    assert called==[selected]
    called.clear();window.analyze('visible');wait(app,window)
    assert set(called)=={str(paths[0]),str(paths[2])}
    window.close()


def test_wheel_anchor_survives_preview_to_full_decode(tmp_path):
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent
    app=QApplication.instance() or QApplication([])
    p=tmp_path/'large.jpg';Image.new('RGB',(4200,2800),'green').save(p)
    window=Window(tmp_path/'cache');window.show();window.import_paths([p]);wait(app,window)
    viewer=window.viewer
    pos=QPoint(viewer.viewport().width()*3//4,viewer.viewport().height()//3)
    before=viewer.mapToScene(pos)
    u,v=before.x()/viewer.pixmap.pixmap().width(),before.y()/viewer.pixmap.pixmap().height()
    def wheel():
        event=QWheelEvent(QPointF(pos),QPointF(viewer.viewport().mapToGlobal(pos)),QPoint(),QPoint(0,120),
            Qt.MouseButton.NoButton,Qt.KeyboardModifier.NoModifier,Qt.ScrollPhase.NoScrollPhase,False)
        viewer.wheelEvent(event);app.processEvents()
    wheel();wait(app,window)
    after=viewer.mapFromScene(QPointF(u*4200,v*2800))
    assert (after-pos).manhattanLength()<=3
    before=viewer.mapToScene(pos)
    wheel()
    assert (viewer.mapFromScene(before)-pos).manhattanLength()<=3
    window.close()


def test_location_saved_without_modifying_photo(tmp_path):
    app=QApplication.instance() or QApplication([])
    p=tmp_path/'bird.jpg';Image.new('RGB',(100,100)).save(p);before=p.read_bytes()
    w=Window(tmp_path/'cache');w.location={'region':'中国香港','place':'米埔'};w.import_paths([p]);wait(app,w)
    assert w.current.location==w.location
    w.location={'region':'中国大陆','place':'深圳'};w.apply_location()
    assert w.library.import_one(p).location==w.location and p.read_bytes()==before
    w.close()
