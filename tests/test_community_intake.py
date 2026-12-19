from __future__ import annotations

import json
import struct
import tempfile
import unittest
import wave
from pathlib import Path

from data_acquisition.community_intake.app import build_public_app, prepare_preview
from data_acquisition.community_intake.store import (
    IntakeError,
    get_public_contribution,
    list_public,
    list_pending,
    review_submission,
    submit_contribution,
    withdraw_contribution,
)


class CommunityIntakeTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def submit_text(self, **kwargs):
        return submit_contribution(
            tharu_text="थारू वाक्य",
            permission_confirmed=True,
            research_training_consent=True,
            out_dir=self.root,
            **kwargs,
        )

    def read_record(self, submission_id):
        return json.loads(
            (self.root / "submissions" / f"{submission_id}.json").read_text(encoding="utf-8")
        )

    def test_text_submission_stays_pending_and_not_training_eligible(self):
        submission_id, receipt = self.submit_text()
        record = self.read_record(submission_id)

        self.assertTrue(receipt)
        self.assertEqual(record["status"], "pending")
        self.assertFalse(record["training_eligible"])
        self.assertEqual(len(list_pending(self.root)), 1)

    def test_immediate_publication_requires_separate_public_release_opt_in(self):
        private_id, _ = submit_contribution(
            tharu_text="private text",
            permission_confirmed=True,
            research_training_consent=True,
            publish_immediately=True,
            consent_version="test-consent",
            out_dir=self.root,
        )
        public_id, _ = submit_contribution(
            tharu_text="public text",
            permission_confirmed=True,
            research_training_consent=True,
            public_release_opt_in=True,
            publish_immediately=True,
            consent_version="test-consent",
            out_dir=self.root,
        )

        self.assertEqual(self.read_record(private_id)["status"], "pending")
        self.assertEqual(self.read_record(public_id)["consent_version"], "test-consent")
        self.assertEqual([item["submission_id"] for item in list_public(self.root)], [public_id])
        self.assertEqual(get_public_contribution(public_id, self.root)["tharu_text"], "public text")
        with self.assertRaises(IntakeError):
            get_public_contribution(private_id, self.root)

    def test_direct_material_requires_rights_and_research_consent(self):
        with self.assertRaises(IntakeError):
            submit_contribution(tharu_text="text", out_dir=self.root)
        with self.assertRaises(IntakeError):
            submit_contribution(
                tharu_text="text",
                permission_confirmed=True,
                out_dir=self.root,
            )

    def test_collection_cannot_open_without_approved_consent_text(self):
        with self.assertRaisesRegex(ValueError, "Approved consent wording"):
            build_public_app(self.root, collection_open=True)

    def test_source_link_is_saved_without_downloading(self):
        submission_id, _ = submit_contribution(
            source_url="https://example.org/tharu-audio",
            out_dir=self.root,
        )
        record = self.read_record(submission_id)

        self.assertEqual(record["source_url"], "https://example.org/tharu-audio")
        self.assertIsNone(record["audio_file"])
        self.assertEqual(record["status"], "pending")

    def test_invalid_source_url_is_rejected(self):
        for url in ("file:///C:/private/audio.wav", "https://[invalid"):
            with self.subTest(url=url), self.assertRaises(IntakeError):
                submit_contribution(source_url=url, out_dir=self.root)

    def test_preview_decodes_audio_and_rejects_missing_input(self):
        audio = self.root / "sample.wav"
        with wave.open(str(audio), "wb") as stream:
            stream.setnchannels(1)
            stream.setsampwidth(2)
            stream.setframerate(16000)
            stream.writeframes(struct.pack("<h", 0) * 1600)

        preview, message = prepare_preview(str(audio))
        missing_preview, missing_message = prepare_preview(None)

        self.assertEqual(preview[0], 16000)
        self.assertEqual(len(preview[1]), 1600)
        self.assertIn("Preview ready", message)
        self.assertIsNone(missing_preview)
        self.assertIn("No recording", missing_message)

    def test_approval_does_not_automatically_enable_training(self):
        submission_id, _ = self.submit_text()

        message = review_submission(submission_id, "approved", out_dir=self.root)

        self.assertIn("not been added", message)
        self.assertEqual(self.read_record(submission_id)["status"], "approved")
        self.assertFalse(self.read_record(submission_id)["training_eligible"])

    def test_rejection_deletes_content_and_leaves_minimal_record(self):
        audio = self.root / "sample.wav"
        audio.write_bytes(b"test audio")
        submission_id, _ = self.submit_text(audio_path=audio)
        record = self.read_record(submission_id)
        self.assertTrue(record["audio_file"].startswith("audio/"))
        stored_audio = self.root / record["audio_file"]

        review_submission(submission_id, "rejected", out_dir=self.root)
        rejected = self.read_record(submission_id)

        self.assertFalse(stored_audio.exists())
        self.assertEqual(rejected["status"], "rejected")
        self.assertNotIn("tharu_text", rejected)
        self.assertNotIn("receipt_code_sha256", rejected)

    def test_receipt_code_withdraws_and_scrubs_contribution(self):
        audio = self.root / "sample.wav"
        audio.write_bytes(b"test audio")
        submission_id, receipt = self.submit_text(
            audio_path=audio,
            public_release_opt_in=True,
            publish_immediately=True,
        )
        record = self.read_record(submission_id)
        self.assertTrue(record["audio_file"].startswith("public_audio/"))
        stored_audio = self.root / record["audio_file"]
        public_record = get_public_contribution(submission_id, self.root)
        self.assertEqual(Path(public_record["audio_path"]).resolve(), stored_audio.resolve())
        self.assertEqual(len(list_public(self.root)), 1)

        self.assertTrue(withdraw_contribution(receipt, out_dir=self.root))
        self.assertFalse(withdraw_contribution(receipt, out_dir=self.root))
        self.assertFalse(stored_audio.exists())
        withdrawn = self.read_record(submission_id)
        self.assertEqual(withdrawn["status"], "withdrawn")
        self.assertNotIn("tharu_text", withdrawn)
        self.assertNotIn("receipt_code_sha256", withdrawn)
        self.assertEqual(list_public(self.root), [])


if __name__ == "__main__":
    unittest.main()
