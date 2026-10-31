import json
from pathlib import Path
import pytest
from birdcull.models import DEFAULT_CLASSIFIER, model_spec, local_identity


def clip_folder(root):
    root.mkdir()
    config = dict(model_cfg=dict(embed_dim=32, vision_cfg=dict(image_size=32,layers=1,width=64,head_width=32,patch_size=16),text_cfg=dict(context_length=77,vocab_size=49408,width=64,heads=2,layers=1)))
    (root/'open_clip_config.json').write_text(json.dumps(config))
    (root/'open_clip_model.safetensors').write_bytes(b'fixture')
    return root, config


def test_defaults_and_model_formats(tmp_path):
    assert model_spec(DEFAULT_CLASSIFIER) == ('openclip', 'hf-hub:imageomics/bioclip-2.5-vith14')
    assert model_spec('hf-hub:owner/custom')[0] == 'openclip'
    assert model_spec('owner/classifier')[0] == 'transformers'
    root,_=clip_folder(tmp_path/'新模型')
    assert model_spec(str(root)) == ('openclip','local-dir:'+str(root.resolve()))
    key=local_identity(root);(root/'open_clip_model.safetensors').write_bytes(b'new weights')
    assert key != local_identity(root)
    with pytest.raises(ValueError): model_spec(str(root/'open_clip_model.safetensors'))
    (root/'open_clip_model.safetensors').unlink()
    with pytest.raises(ValueError): model_spec(str(root))


def test_transformers_local_directory(tmp_path):
    (tmp_path/'config.json').write_text(json.dumps({'id2label':{'0':'Mallard'}}))
    (tmp_path/'preprocessor_config.json').write_text('{}')
    (tmp_path/'model.safetensors').write_bytes(b'fixture')
    assert model_spec(str(tmp_path)) == ('transformers',str(tmp_path.resolve()))


def test_ui_selection_and_import_persist(tmp_path):
    from PySide6.QtWidgets import QApplication
    from birdcull.app import Window,Settings
    app=QApplication.instance() or QApplication([])
    w=Window(tmp_path/'cache');assert w.classifier == DEFAULT_CLASSIFIER
    d=Settings(w);assert d.model_selector.currentData() == DEFAULT_CLASSIFIER
    directory,_=clip_folder(tmp_path/'本地 model')
    d.select_model_directory(directory)
    assert d.model_selector.currentData() == str(directory.resolve())
    w.classifier=d.classifier.text();w.imported_models=d.imported_models;w.save_preferences();w.close()
    restored=Window(tmp_path/'cache')
    assert restored.classifier == str(directory.resolve()) and restored.imported_models == [str(directory.resolve())]
    restored.close()


def test_real_openclip_local_loading_and_embedding_cache(tmp_path,monkeypatch):
    torch=pytest.importorskip('torch');oc=pytest.importorskip('open_clip')
    from safetensors.torch import save_file
    from PIL import Image
    import birdcull.bioclip as module
    root,config=clip_folder(tmp_path/'local model')
    (root/'open_clip_model.safetensors').unlink()
    # Small random architecture validates the loader; it is not an accuracy benchmark.
    oc.add_model_config(root/'open_clip_config.json')
    model=oc.create_model('local-dir:'+str(root),load_weights=False)
    save_file(model.state_dict(),str(root/'open_clip_model.safetensors'))
    labels=[dict(class_='Aves',scientific=s,en=s) for s in ['Anas platyrhynchos','Parus major','Passer domesticus']]
    for label in labels: label['class']=label.pop('class_')
    monkeypatch.setattr(module,'taxonomy',lambda:labels)
    engine=module.BioCLIPClassifier('cpu',tmp_path/'cache',str(root))
    result=engine.classify(Image.new('RGB',(64,64),'green'))
    assert len(result)==3 and all(x['uncalibrated'] for x in result)
    assert abs(sum(x['confidence'] for x in result)-1)<.0001
    def no_encode(*a,**k): raise AssertionError('cached text must not be encoded again')
    monkeypatch.setattr(type(engine.model),'encode_text',no_encode)
    module.BioCLIPClassifier('cpu',tmp_path/'cache',str(root))
