#!/usr/bin/env python3
"""Prepare a new source-only publication tree; do not initialize Git or upload."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess

from verify_code_release import (FINAL_INDEX_SHA256,FINAL_INDEX_NAME,MANIFEST_NAME,
    SOURCE_SUFFIXES,SOURCE_NAMES,STATIC_JSON_NAMES,ASSET_SUFFIXES,REQUIRED_HELPERS,
    NOMINAL_MODULES,require,digest,digest_bytes,safe_relative,allowed_file,
    assert_regular,parse_python,verify_release)

PRUNE = {'.git','.venv','venv','__pycache__','.pytest_cache','.mypy_cache',
    '.ruff_cache','node_modules','build','dist','.tox','.nox','.idea','.vscode',
    '.ssh','.aws','.azure','.kube','.gnupg'}

README = """# Kinova wheel insertion: code release

This publication contains project source, required tracked simulation assets,
static method specifications, tests, and the evaluated frozen implementation.
It excludes trained checkpoints, datasets, raw trajectories, experiment results,
plots, reports, recordings, archives, logs, calibration fits and normalizers.
The source checkout and its experiment directories are not modified.

## Layout

- `kinova_wheel/`, `scripts/`, `tests/`: current project source and required
  runtime assets. The existing top-level build configuration and licenses are
  included. Historical tests may require separately supplied fixtures.
- `runs/diagnostics/*.py`: the nominal helper import closure used by the frozen
  runtime harness. This directory contains code only, not experimental runs.
- `research/frozen_final/`: selected source files from the evaluated final
  archive, preserving their original relative paths. It includes the frozen
  controller, PPO/CFM execution adapters, target and CFM training implementations,
  package tests and permitted static specifications.
- `tools/`: release preparation and independent verification utilities.
- `source_manifest.json`: exact relative file paths, SHA256 values and source
  roles. The manifest excludes itself to avoid a self-referential checksum.

## Environment and external prerequisites

Use the project's compatible Linux simulation environment and a separately
installed ManiSkill/SAPIEN checkout. The project does not vendor those libraries.
Install project code with `python -m pip install -e .` after its external
dependencies are available. Required robot and wheel CAD/texture assets remain
subject to the included project and third-party licenses.

This code-only publication is not a complete archived experiment bundle.
Historical final-evaluation launchers deliberately require the original external
checkpoints, training inputs, calibration/normalization files, evaluation
metadata and hash indexes. Those inputs are not uploaded by these tools.
Consequently, do not assume a fresh clone can reproduce the numerical final
evaluation without separately supplying the original artifacts. Package
manifests in historical source directories describe their original complete
tool packages; excluded progress/result metadata is not fabricated to satisfy
their checks. Use the original immutable experiment bundle when executing those
archive-bound wrappers. No algorithm or safety threshold is changed here.

The direct action-target and CFM trainers accept external `--dataset-dir` and
`--output-dir` arguments. Training data, weights and derived normalization stay
outside this publication. A checkpoint hash in source identifies an external
artifact; it does not distribute that artifact.

## Verification

Run `python -B tools/verify_code_release.py --release-dir .` to check every
published file, exact coverage, artifact exclusions, Python syntax and required
source-module counts. The verifier imports no project code and performs no
model inference, simulation, Git operation or network access. It ignores only a
real top-level `.git/` metadata directory after repository initialization.

The evaluated final source-index identity is:
`dd0e060046e0da07db76507aa65905b099c9de3b290d3c37cf0acf749c912517`.
Every copied archived file was checked against that original index at export.
"""


def directory_argument(value,label):
    path=Path(value).expanduser().absolute()
    require(not path.is_symlink(), label+' may not be a symlink')
    require(path.is_dir(), label+' directory does not exist: '+str(path))
    return path.resolve()


def read_final_index(final):
    path=final/FINAL_INDEX_NAME
    assert_regular(path,final)
    require(digest(path)==FINAL_INDEX_SHA256,'Final source index differs from the evaluated archive')
    entries={}
    for line in path.read_text(encoding='ascii').splitlines():
        require(len(line)>=67 and line[64:66] in ('  ',' *'),'Malformed final index entry')
        checksum,name=line[:64],line[66:]
        if name.startswith('./'):name=name[2:]
        safe_relative(name)
        require(name not in entries and len(checksum)==64 and all(c in '0123456789abcdef' for c in checksum),
                'Duplicate/invalid final index entry')
        entries[name]=checksum
    return entries


def project_sources(project):
    for folder in ('kinova_wheel','scripts','tests'):
        root=project/folder
        require(root.is_dir() and not root.is_symlink(),'Required project source directory missing: '+folder)
        for parent,dirs,files in os.walk(root,followlinks=False):
            parent=Path(parent)
            dirs[:]=sorted(d for d in dirs if d not in PRUNE and not (parent==project/'kinova_wheel' and d=='assets'))
            for name in dirs:
                require(not (parent/name).is_symlink(),'Source directory symlink: '+str(parent/name))
            for name in sorted(files):
                p=parent/name
                if folder=='scripts' and name=='baseline_manifest.json':
                    yield p,p.relative_to(project).as_posix(),'project_configuration',None
                elif p.suffix.lower() in SOURCE_SUFFIXES or name in SOURCE_NAMES:
                    yield p,p.relative_to(project).as_posix(),'current_project_source',None
    for p in sorted(project.iterdir()):
        name=p.name
        if name.upper().startswith(('LICENSE','COPYING')) and (p.is_file() or p.is_symlink()):
            yield p,name,'license',None
        elif name in ('pyproject.toml','setup.py','setup.cfg','CMakeLists.txt','package.xml') or (
                name.startswith('requirements') and p.suffix=='.txt'):
            yield p,name,'project_configuration',None
    result=subprocess.run(['git','-C',str(project),'ls-files','-z','--','kinova_wheel/assets'],
                          capture_output=True,check=False)
    require(result.returncode==0,'Cannot inventory tracked runtime assets; use the actual project Git checkout')
    assets=[name for name in result.stdout.decode('utf-8').split('\0') if name]
    require(bool(assets),'No tracked runtime assets found')
    for name in assets:
        safe_relative(name)
        p=project/name
        require(p.suffix.lower() in ASSET_SUFFIXES,'Unapproved tracked asset requires review: '+name)
        yield p,name,'runtime_asset',None
    for relative in REQUIRED_HELPERS:
        yield project/relative,relative,'current_project_source',None
    for name in NOMINAL_MODULES:
        relative='runs/diagnostics/'+name+'.py'
        yield project/relative,relative,'nominal_helper',None


def archived_sources(final,entries):
    readmes=set()
    for relative,checksum in entries.items():
        if Path(relative).name!='package_manifest.json':continue
        path=final/relative
        assert_regular(path,final)
        require(digest(path)==checksum,'Archived package manifest differs: '+relative)
        package=json.loads(path.read_text(encoding='utf-8'))
        listed=package.get('files_sha256',{})
        if isinstance(listed,dict) and 'README_EN.txt' in listed:
            readmes.add((Path(relative).parent/'README_EN.txt').as_posix())
    for relative,checksum in entries.items():
        p=Path(relative)
        if p.suffix in ('.py','.sh'):
            role='frozen_final_source'
        elif p.name in STATIC_JSON_NAMES:
            role='static_configuration'
        elif relative in readmes:
            role='technical_readme'
        else:
            continue
        yield final/relative,'research/frozen_final/'+relative,role,checksum


def prepare(project,final,output):
    project=directory_argument(project,'Project')
    final=directory_argument(final,'Final archive')
    raw_output=Path(output).expanduser().absolute()
    require(not raw_output.exists() and not raw_output.is_symlink(),'Output directory must not exist')
    output=raw_output.resolve()
    require(not output.is_relative_to(project) and not output.is_relative_to(final),
            'Publication directory must be outside the source checkout and final archive')
    require(output.parent.is_dir(),'Output parent directory must already exist')
    entries=read_final_index(final)
    chosen={}
    for path,relative,role,expected in [*project_sources(project),*archived_sources(final,entries)]:
        allowed_file(relative,role)
        root=final if relative.startswith('research/frozen_final/') else project
        assert_regular(path,root)
        checksum=digest(path)
        if expected is not None:
            require(checksum==expected,'Archived source differs: '+str(path))
        if role=='technical_readme':
            require(path.read_bytes().isascii(),'Technical package README must be ASCII English: '+relative)
        parse_python(path.read_bytes(),relative)
        if relative in chosen:
            require(chosen[relative][2]==checksum,'Source destination collision: '+relative)
            continue
        chosen[relative]=(path,role,checksum)
    tools=Path(__file__).resolve().parent
    tool_names=['prepare_code_release.py','verify_code_release.py']
    if (tools/'publish_code_release.sh').exists():
        tool_names.append('publish_code_release.sh')
    for name in tool_names:
        path=tools/name
        assert_regular(path,tools)
        relative='tools/'+name
        parse_python(path.read_bytes(),relative)
        chosen[relative]=(path,'release_tool',digest(path))
    expected_counts=dict(frozen_runner_python_files=sum(
        p.startswith('research/frozen_final/frozen_runner/') and len(Path(p).parts)==4 and p.endswith('.py') for p in chosen),
        final_entrypoint_python_files=sum(
        p.startswith('research/frozen_final/sources/') and len(Path(p).parts)==4 and p.endswith('.py') for p in chosen))
    require(expected_counts==dict(frozen_runner_python_files=79,final_entrypoint_python_files=25),
            'Final source module counts do not match the evaluated archive')
    output.mkdir()
    records=[]
    for relative,(source,role,checksum) in sorted(chosen.items()):
        data=source.read_bytes()
        require(digest_bytes(data)==checksum,'Source changed while preparing publication: '+str(source))
        target=output/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        with target.open('xb') as stream:stream.write(data)
        if source.suffix=='.sh':target.chmod(0o755)
        records.append(dict(path=relative,sha256=checksum,source_role=role))
    readme=README.encode('ascii')
    (output/'README_CODE_RELEASE.md').write_bytes(readme)
    records.append(dict(path='README_CODE_RELEASE.md',sha256=digest_bytes(readme),source_role='technical_readme'))
    manifest=dict(schema_version=1,canonical_final_index_relative_path=FINAL_INDEX_NAME,
        canonical_final_index_sha256=FINAL_INDEX_SHA256,required_module_counts=expected_counts,
        files=sorted(records,key=lambda x:x['path']))
    (output/MANIFEST_NAME).write_text(json.dumps(manifest,indent=2,ensure_ascii=True)+'\n',encoding='ascii')
    result=verify_release(output)
    result.update(status='CODE_RELEASE_PREPARED',archived_files_checked_against_index=sum(
        r['path'].startswith('research/frozen_final/') for r in records),
        original_checkout_modified=False,git_initialized=False,uploads_performed=False)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-dir',type=Path,required=True)
    parser.add_argument('--final-run',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(prepare(args.project_dir,args.final_run,args.output_dir),indent=2,ensure_ascii=True))


if __name__ == '__main__':
    main()
