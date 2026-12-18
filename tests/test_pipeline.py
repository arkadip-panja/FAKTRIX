"""Unit tests for FAKTRIX preprocessing, stylometry, and API schema."""

import unittest

from src.preprocess import clean_text, extract_stylometric_features, fuse_title_and_body, strip_source_leakage, stylometric_matrix


class TestFaktrixPreprocess(unittest.TestCase):
    def test_strip_source_leakage_removes_wire_tags_and_urls(self):
        raw = "WASHINGTON (Reuters) - Officials announced a new policy at https://example.com/news"
        cleaned = strip_source_leakage(raw)
        self.assertNotIn("Reuters", cleaned)
        self.assertNotIn("https://", cleaned)

    def test_clean_text_lowercases_and_strips_punctuation(self):
        cleaned = clean_text("SHOCKING!! Check this out: 100% REAL?")
        self.assertEqual(cleaned, "shocking check this out 100 real")

    def test_stylometric_features_detect_sensationalism(self):
        fake = "SHOCKING!! URGENT SECRET LEAK!! SHARE BEFORE THEY DELETE IT!!"
        real = "The municipal transit authority published its quarterly maintenance report on Monday."
        f_fake = extract_stylometric_features(fake)
        f_real = extract_stylometric_features(real)
        self.assertGreater(f_fake["uppercase_ratio"], f_real["uppercase_ratio"])
        self.assertGreater(f_fake["exclamation_density"], f_real["exclamation_density"])
        self.assertGreater(f_fake["sensational_ratio"], f_real["sensational_ratio"])

    def test_stylometric_matrix_shape(self):
        mat = stylometric_matrix(["First article.", "Second article!!"])
        self.assertEqual(mat.shape, (2, 8))

    def test_fuse_title_and_body(self):
        self.assertEqual(fuse_title_and_body("Headline", "Body text"), "Headline. Body text")


if __name__ == "__main__":
    unittest.main()
