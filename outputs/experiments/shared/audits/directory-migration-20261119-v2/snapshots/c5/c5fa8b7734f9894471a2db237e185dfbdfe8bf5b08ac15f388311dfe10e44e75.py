import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.audit_b3_delivery import verify_command_evidence, verify_team_metadata, verify_visual_evidence
from src.evaluate_baselines import file_sha256, write_json


class DeliveryEvidenceTests(unittest.TestCase):
    def make_command_evidence(self, root):
        (root/'src').mkdir()
        source = root/'src/example.py'
        source.write_text('VALUE = 1\n', encoding='utf-8')
        unit_log = root/'unittest.log'
        unit_log.write_text('Ran 2 tests in 0.01s\n\nOK\n', encoding='utf-8')
        pip_log = root/'pip-check.log'
        pip_log.write_text('No broken requirements found.\n', encoding='utf-8')
        evidence = root/'verification.json'
        write_json(evidence, {'source_sha256': {'src/example.py': file_sha256(source)},
                             'commands': {
                                 'unittest': {'exit_code': 0, 'log': unit_log.name, 'cwd': str(root),
                                              'argv': [str(root/'python.exe'), '-m', 'unittest', 'discover', '-s', 'tests', '-v'],
                                              'log_sha256': file_sha256(unit_log), 'tests_run': 2},
                                 'pip-check': {'exit_code': 0, 'log': pip_log.name, 'cwd': str(root),
                                               'argv': [str(root/'python.exe'), '-m', 'pip', 'check'],
                                               'log_sha256': file_sha256(pip_log)},
                             }})
        return evidence

    def test_changed_or_new_python_sources_invalidate_test_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            evidence = self.make_command_evidence(root)
            with patch('scripts.audit_b3_delivery.ROOT', root):
                self.assertEqual(verify_command_evidence(evidence), 2)
                source = root/'src/example.py'
                source.write_text('VALUE = 2\n', encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'stale'):
                    verify_command_evidence(evidence)
                source.write_text('VALUE = 1\n', encoding='utf-8')
                (root/'src/new.py').write_text('VALUE = 3\n', encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'current Python sources'):
                    verify_command_evidence(evidence)

    def test_tampered_log_or_failed_command_cannot_claim_success(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            evidence = self.make_command_evidence(root)
            with patch('scripts.audit_b3_delivery.ROOT', root):
                (root/'unittest.log').write_text('FAILED (failures=1)\n', encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'command verification'):
                    verify_command_evidence(evidence)
                report = json.loads(evidence.read_text(encoding='utf-8'))
                report['commands']['unittest']['log_sha256'] = file_sha256(root/'unittest.log')
                write_json(evidence, report)
                with self.assertRaisesRegex(ValueError, 'successful test count'):
                    verify_command_evidence(evidence)
                report['commands']['pip-check']['exit_code'] = 1
                write_json(evidence, report)
                with self.assertRaisesRegex(ValueError, 'command verification'):
                    verify_command_evidence(evidence)

    def test_visual_review_must_cover_final_artifacts_and_all_pages(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            delivery = root/'delivery'
            artifacts = delivery/'deliverables'
            artifacts.mkdir(parents=True)
            pdf = artifacts/'proposal.pdf'
            pdf.write_bytes(b'final PDF')
            presentation = artifacts/'presentation-final.pptx'
            presentation.write_bytes(b'final PPTX')
            images = []
            for number in range(11):
                image = root/f'page-{number}.png'
                image.write_bytes(f'page {number}'.encode())
                images.append(image.name)
            sources = {p.relative_to(root).as_posix(): file_sha256(p)
                       for p in (pdf, presentation, *(root/name for name in images))}
            renders = []
            for artifact, pages in ((pdf, images[:1]), (presentation, images[1:])):
                receipt = root/(artifact.stem+'-render.json')
                records = [{'page_number': number, 'image': image, 'image_sha256': file_sha256(root/image)}
                           for number, image in enumerate(pages, 1)]
                write_json(receipt, {'source': str(artifact), 'source_sha256': file_sha256(artifact), 'renders': records})
                sources[receipt.name] = file_sha256(receipt)
                renders.extend({'artifact': artifact.relative_to(root).as_posix(), 'artifact_sha256': file_sha256(artifact),
                                **record, 'render_receipt': receipt.name} for record in records)
            evidence = root/'visual.json'
            report = {'source_sha256': sources, 'reviewed_images': images, 'renders': renders, 'visually_reviewed': True}
            write_json(evidence, report)
            pdfs = {'proposal': {'pages': 1, 'sha256': file_sha256(pdf)}}
            with patch('scripts.audit_b3_delivery.ROOT', root), patch('scripts.audit_b3_delivery.DELIVERY', delivery):
                verify_visual_evidence(evidence, pdfs, presentation)
                report['reviewed_images'] = images[:-1]
                write_json(evidence, report)
                with self.assertRaisesRegex(ValueError, 'every final PDF page'):
                    verify_visual_evidence(evidence, pdfs, presentation)
                report['reviewed_images'] = images
                receipt = root/renders[0]['render_receipt']
                stale = json.loads(receipt.read_text(encoding='utf-8'))
                stale['source_sha256'] = '0'*64
                write_json(receipt, stale)
                report['source_sha256'][receipt.name] = file_sha256(receipt)
                write_json(evidence, report)
                with self.assertRaisesRegex(ValueError, 'final artifact version'):
                    verify_visual_evidence(evidence, pdfs, presentation)
                pdf.write_bytes(b'revised PDF after review')
                with self.assertRaisesRegex(ValueError, 'stale'):
                    verify_visual_evidence(evidence, pdfs, presentation)

    def test_partial_suite_foreign_directory_and_mixed_interpreter_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            evidence = self.make_command_evidence(root)
            original = json.loads(evidence.read_text(encoding='utf-8'))
            with patch('scripts.audit_b3_delivery.ROOT', root):
                for command, field, value in (
                    ('unittest', 'argv', [str(root/'python.exe'), '-m', 'unittest', 'test_one']),
                    ('unittest', 'cwd', str(root/'other-project')),
                    ('pip-check', 'argv', [str(root/'other-python.exe'), '-m', 'pip', 'check']),
                ):
                    report = json.loads(json.dumps(original))
                    report['commands'][command][field] = value
                    write_json(evidence, report)
                    with self.assertRaises(ValueError):
                        verify_command_evidence(evidence)

    def test_pending_and_supplied_members_are_distinct_from_verified_identities(self):
        metadata = {'members': [], 'team_size_min': 2, 'team_size_max': 3}
        self.assertEqual(verify_team_metadata(metadata), 0)
        metadata['members'] = [{'name': 'Member A', 'student_id': 'A'}, {'name': 'Member B', 'student_id': 'B'}]
        self.assertEqual(verify_team_metadata(metadata), 2)
        metadata['members'][1]['student_id'] = 'A'
        with self.assertRaisesRegex(ValueError, 'unique'):
            verify_team_metadata(metadata)
        metadata['members'] = [{'name': 'Member A', 'student_id': 'A'}]
        with self.assertRaisesRegex(ValueError, 'team size'):
            verify_team_metadata(metadata)


if __name__ == '__main__':
    unittest.main()
