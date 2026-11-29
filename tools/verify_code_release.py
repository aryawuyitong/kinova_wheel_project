#!/usr/bin/env python3
"""Verify an exact code-only release without importing project code or using Git."""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import hashlib
import json
import os
from pathlib import Path, PurePosixPath

FINAL_INDEX_SHA256 = 'dd0e060046e0da07db76507aa65905b099c9de3b290d3c37cf0acf749c912517'
FINAL_INDEX_NAME = 'classical_first_final_files.sha256'
MANIFEST_NAME = 'source_manifest.json'
SOURCE_SUFFIXES = frozenset({'.py','.sh','.toml','.cfg','.ini','.yaml','.yml','.rviz',
    '.urdf','.srdf','.xacro','.c','.cc','.cpp','.cxx','.h','.hh','.hpp','.hxx','.cmake'})
SOURCE_NAMES = frozenset({'CMakeLists.txt','package.xml','setup.py','setup.cfg','pyproject.toml'})
STATIC_JSON_NAMES = frozenset({'final_test_plan.json','repair_spec.json',
    'historical_teacher_plan.json','runtime_contract.json','package_manifest.json'})
ASSET_SUFFIXES = frozenset({'.stl','.ply','.dae','.obj','.mtl','.glb','.gltf',
    '.step','.stp','.iges','.igs','.png','.jpg','.jpeg','.webp','.tga','.bmp',
    '.urdf','.srdf','.xacro','.xml','.yaml','.yml','.cfg','.ini'})
DENIED_SUFFIXES = frozenset({'.pt','.pth','.ckpt','.npz','.npy','.jsonl','.csv','.tsv',
    '.pdf','.docx','.doc','.tex','.bib','.mp4','.mov','.avi','.mkv','.webm','.m4a',
    '.mp3','.wav','.zip','.tar','.gz','.tgz','.bz2','.xz','.7z','.rar','.log',
    '.bag','.mcap','.h5','.hdf5','.onnx','.safetensors','.pkl','.pickle',
    '.pem','.key','.p12','.pfx'})
SECRET_PARTS = frozenset({'.ssh','.aws','.azure','.kube','.gnupg','.config',
    'credentials','id_rsa','id_ed25519','id_ecdsa','authorized_keys','known_hosts'})
ROLES = frozenset({'current_project_source','runtime_asset','project_configuration',
    'license','nominal_helper','frozen_final_source','static_configuration',
    'technical_readme','release_tool'})
REQUIRED_HELPERS = (
    'scripts/diagnostics/insertion_safety/paired_nominal_worker.py',
    'scripts/diagnostics/insertion_safety/validated/reference_geometry.py',
    'scripts/diagnostics/insertion_safety/validated/training_observer.py',
)
NOMINAL_MODULES = (
    'run_nominal_filter_pair','probe_lateral_priority','probe_wheel_pose_observation',
    'check_f_offline','check_f_half_action','run_f_handoff_test','run_f_early_entry',
    'run_f_guarded_release','run_f_guarded_half','run_f_seating_reserve',
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def safe_relative(value):
    require(isinstance(value,str) and bool(value), 'Expected a relative path')
    require('\\' not in value and not any(ord(c)<32 for c in value), 'Unsafe path characters')
    parts = value.split('/')
    require(not any(p in ('','.', '..') for p in parts), 'Unsafe relative path: '+value)
    require(not PurePosixPath(value).is_absolute(), 'Absolute manifest path')
    require(not any(p.lower() in SECRET_PARTS or p == '.git' or p.startswith('.env') for p in parts),
            'Private or Git path is not a release file: '+value)
    return PurePosixPath(value)


def source_filename(path):
    p = PurePosixPath(path)
    return p.suffix.lower() in SOURCE_SUFFIXES or p.name in SOURCE_NAMES


def allowed_file(relative, role):
    p = safe_relative(relative)
    require(role in ROLES, 'Unknown source role: '+str(role))
    require(p.suffix.lower() not in DENIED_SUFFIXES, 'Forbidden artifact suffix: '+relative)
    if role == 'runtime_asset':
        require(str(p).startswith('kinova_wheel/assets/'), 'Asset outside required runtime assets')
        require(p.suffix.lower() in ASSET_SUFFIXES, 'Unapproved runtime asset: '+relative)
    elif role == 'static_configuration':
        require(str(p).startswith('research/frozen_final/') and p.name in STATIC_JSON_NAMES,
                'Non-static archived JSON: '+relative)
    elif role == 'technical_readme':
        require(relative == 'README_CODE_RELEASE.md' or
                (str(p).startswith('research/frozen_final/') and p.name == 'README_EN.txt'),
                'Unapproved documentation: '+relative)
    elif role == 'license':
        require(len(p.parts)==1 and (p.name.upper().startswith('LICENSE') or p.name.upper().startswith('COPYING')),
                'License must be an explicit top-level license file')
    elif role == 'project_configuration':
        top_config=len(p.parts)==1 and (source_filename(relative) or
                (p.name.startswith('requirements') and p.suffix=='.txt'))
        baseline_config=str(p).startswith('scripts/') and p.name=='baseline_manifest.json'
        require(top_config or baseline_config, 'Unapproved project configuration')
    else:
        require(source_filename(relative), 'Non-code file in source role: '+relative)
        if role == 'frozen_final_source':
            require(str(p).startswith('research/frozen_final/') and p.suffix in ('.py','.sh'),
                    'Archived source is not Python or shell')
        if p.suffix.lower() in ASSET_SUFFIXES and p.suffix.lower() not in SOURCE_SUFFIXES:
            raise ValueError('An asset requires an explicit runtime-asset role: '+relative)
    return True


def assert_regular(path, root):
    path,root = Path(path),Path(root)
    require(path.is_relative_to(root), 'Selected source escapes its root')
    require(not root.is_symlink(), 'Source root is a symlink')
    current = root
    for part in path.relative_to(root).parts:
        current = current/part
        require(not current.is_symlink(), 'Selected path is a symlink: '+str(current))
    require(path.is_file(), 'Selected path is not a regular file: '+str(path))


def parse_python(data, name):
    if PurePosixPath(name).suffix == '.py':
        ast.parse(data, filename=name)


def verify_release(root):
    raw_root = Path(root).expanduser().absolute()
    require(not raw_root.is_symlink(), 'Release root may not be a symlink')
    root = raw_root.resolve()
    require(root.is_dir(), 'Release directory is missing')
    assert_regular(root/MANIFEST_NAME,root)
    manifest = json.loads((root/MANIFEST_NAME).read_text(encoding='utf-8'))
    require(manifest.get('schema_version') == 1, 'Unknown release manifest schema')
    require(manifest.get('canonical_final_index_sha256') == FINAL_INDEX_SHA256,
            'Evaluated final index identity differs')
    require(manifest.get('canonical_final_index_relative_path') == FINAL_INDEX_NAME,
            'Final index name differs')
    records = manifest.get('files')
    require(isinstance(records,list) and bool(records), 'Release file manifest is empty')
    expected = {}
    for record in records:
        require(set(record)=={'path','sha256','source_role'}, 'Unexpected file-manifest fields')
        name, checksum, role = record['path'],record['sha256'],record['source_role']
        safe_relative(name)
        require(name != MANIFEST_NAME and name not in expected, 'Duplicate/self manifest entry')
        require(isinstance(checksum,str) and len(checksum)==64 and all(c in '0123456789abcdef' for c in checksum),
                'Invalid file checksum')
        allowed_file(name,role)
        assert_regular(root/name,root)
        require(digest(root/name)==checksum, 'Release file differs: '+name)
        if role=='technical_readme':
            require((root/name).read_bytes().isascii(),'Technical README is not ASCII English: '+name)
        parse_python((root/name).read_bytes(),name)
        expected[name]=record
    actual = set()
    for parent, directories, files in os.walk(root,followlinks=False):
        parent=Path(parent)
        if parent == root and '.git' in directories:
            require(not (root/'.git').is_symlink(), 'Git metadata directory is a symlink')
            directories.remove('.git')
        for name in directories:
            path=parent/name
            require(not path.is_symlink(), 'Unlisted directory symlink: '+str(path))
            safe_relative(path.relative_to(root).as_posix())
        for name in files:
            path=parent/name
            require(not path.is_symlink(), 'Unlisted file symlink: '+str(path))
            relative=path.relative_to(root).as_posix()
            if relative == '.git':
                raise ValueError('Git worktree pointer files are not accepted in a release')
            safe_relative(relative)
            actual.add(relative)
    require(actual == set(expected)|{MANIFEST_NAME},
            'Exact release coverage differs; missing='+str(sorted(set(expected)-actual))+
            '; unexpected='+str(sorted(actual-set(expected)-{MANIFEST_NAME})))
    for name in REQUIRED_HELPERS:
        require(name in expected, 'Required restored helper is absent: '+name)
    for name in NOMINAL_MODULES:
        require('runs/diagnostics/'+name+'.py' in expected, 'Required nominal helper is absent: '+name)
    counts = {
        'frozen_runner_python_files': sum(p.startswith('research/frozen_final/frozen_runner/') and
            len(PurePosixPath(p).parts)==4 and p.endswith('.py') for p in expected),
        'final_entrypoint_python_files': sum(p.startswith('research/frozen_final/sources/') and
            len(PurePosixPath(p).parts)==4 and p.endswith('.py') for p in expected),
    }
    require(counts['frozen_runner_python_files']==79, 'Expected exactly79 frozen runner modules')
    require(counts['final_entrypoint_python_files']==25, 'Expected exactly25 final entrypoint modules')
    require(manifest.get('required_module_counts') == counts, 'Declared final module counts differ')
    require('README_CODE_RELEASE.md' in expected and 'tools/verify_code_release.py' in expected,
            'Release instructions/verifier missing')
    return dict(status='CODE_RELEASE_VERIFIED',release_directory=str(root),files_verified=len(expected),
        manifest_sha256=digest(root/MANIFEST_NAME),role_counts=dict(Counter(r['source_role'] for r in records)),
        **counts,project_code_imported=False,models_loaded=False,git_or_network_used=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release-dir',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(verify_release(args.release_dir),indent=2,ensure_ascii=True))


if __name__ == '__main__':
    main()
