"""Load inspected classes from the unchanged, pinned Apache-2.0 source snapshot."""

import ast
import hashlib
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


SNAPSHOT = Path(__file__).resolve().parent.parent/'third_party/confidnet'
COMMIT = '57d4a056adab1eb75f4a54c73422e60751ea3709'


def checked_tree(relative):
    metadata = json.loads((SNAPSHOT/'UPSTREAM.json').read_text(encoding='utf-8'))
    if metadata['commit'] != COMMIT:
        raise ValueError('Unexpected upstream source version.')
    path = SNAPSHOT/'upstream'/relative
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != metadata['files'][relative]['sha256']:
        raise ValueError('Upstream source snapshot changed: '+relative)
    return ast.parse(content.decode('utf-8'), filename=str(path)), str(path)


def load_reference_classes():
    namespace = {'torch': torch, 'nn': nn, 'F': F, 'np': np, 'LOGGER': logging.getLogger('confidnet-reference')}
    files = [('confidnet/models/model.py', ('AbstractModel',)),
             ('confidnet/models/vgg16.py', ('Conv2dSame', 'VGG16')),
             ('confidnet/models/vgg16_selfconfid_classic.py', ('VGG16SelfConfidClassic',)),
             ('confidnet/models/vgg16_selfconfid_cloning.py', ('VGG16SelfConfidCloning',))]
    for relative, names in files:
        tree, filename = checked_tree(relative)
        selected = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name in names]
        if {node.name for node in selected} != set(names):
            raise ValueError('Reference class missing.')
        exec(compile(ast.Module(body=selected, type_ignores=[]), filename, 'exec'), namespace)
    tree, filename = checked_tree('confidnet/utils/misc.py')
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'one_hot_embedding')
    exec(compile(ast.Module(body=[function], type_ignores=[]), filename, 'exec'), namespace)
    namespace['misc'] = SimpleNamespace(one_hot_embedding=namespace['one_hot_embedding'])
    tree, filename = checked_tree('confidnet/utils/losses.py')
    loss = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'SelfConfidMSELoss')
    exec(compile(ast.Module(body=[loss], type_ignores=[]), filename, 'exec'), namespace)
    # Execute the exact upstream confidence statements on already-computed features.
    tree, filename = checked_tree('confidnet/models/vgg16_selfconfid_classic.py')
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef))
    forward = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == 'forward')
    body = [node for node in forward.body if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == 'uncertainty' for target in node.targets)]
    function = ast.parse('def reference_head(self, out):\n    pass').body[0]
    function.body = body+[ast.Return(value=ast.Name(id='uncertainty', ctx=ast.Load()))]
    exec(compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])), filename, 'exec'), namespace)
    return namespace
