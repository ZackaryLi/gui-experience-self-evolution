import os
import tempfile
import unittest
from pathlib import Path

from plan_generation_ood import SkillLoadError, SkillLoader


def skill_text(name="custom", version="1.0.0", body="受控 Skill 正文"):
    return (
        "---\n"
        f"name: {name}\n"
        f"version: {version}\n"
        "description: 用于测试的受控 Skill\n"
        "---\n\n"
        f"{body}\n"
    )


class SkillLoaderTest(unittest.TestCase):
    def test_default_list_returns_only_whitelisted_metadata(self):
        skills = SkillLoader().list_skills()
        self.assertEqual(
            [skill.name for skill in skills],
            ["diagnosis_summary", "experience_revision", "initial_experience"],
        )
        expected_versions = {
            "diagnosis_summary": "1.0.0",
            "experience_revision": "1.1.0",
            "initial_experience": "1.0.0",
        }
        for skill in skills:
            self.assertEqual(skill.version, expected_versions[skill.name])
            self.assertTrue(skill.description)
            self.assertFalse(hasattr(skill, "content"))

    def test_load_returns_body_and_stable_content_hash(self):
        loader = SkillLoader()
        document = loader.load("experience_revision")
        repeated = loader.load("experience_revision")

        self.assertEqual(document.metadata.name, "experience_revision")
        self.assertIn("OOD 经验修订规范", document.content)
        self.assertNotIn("name: experience_revision", document.content)
        self.assertEqual(len(document.content_hash), 64)
        self.assertEqual(document.content_hash, repeated.content_hash)

    def test_unknown_traversal_and_absolute_names_are_rejected(self):
        loader = SkillLoader()
        for name in ("unknown", "../experience_revision", "/tmp/skill", "a/b", ""):
            with self.subTest(name=name), self.assertRaises(SkillLoadError):
                loader.load(name)

    def test_invalid_frontmatter_is_rejected(self):
        invalid_documents = [
            skill_text().replace("version: 1.0.0\n", ""),
            skill_text().replace("name: custom", "name: other"),
            skill_text().replace(
                "description: 用于测试的受控 Skill",
                "description: 第一个\ndescription: 第二个",
            ),
            skill_text().replace("description:", "unknown:", 1),
            "没有 frontmatter",
            "---\nname: custom\nversion: 1\n",
        ]
        for content in invalid_documents:
            with self.subTest(content=content), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                path = root / "custom" / "SKILL.md"
                path.parent.mkdir()
                path.write_text(content, encoding="utf-8")
                with self.assertRaises(SkillLoadError):
                    SkillLoader(root=root, allowed_names={"custom"}).load("custom")

    def test_empty_body_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "custom" / "SKILL.md"
            path.parent.mkdir()
            path.write_text(skill_text(body="  \n"), encoding="utf-8")
            with self.assertRaises(SkillLoadError):
                SkillLoader(root=root, allowed_names={"custom"}).load("custom")

    def test_oversized_skill_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "custom" / "SKILL.md"
            path.parent.mkdir()
            path.write_text(skill_text(body="很长的正文"), encoding="utf-8")
            with self.assertRaises(SkillLoadError):
                SkillLoader(
                    root=root,
                    allowed_names={"custom"},
                    max_bytes=10,
                ).load("custom")

    def test_missing_skill_is_not_silently_created(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            loader = SkillLoader(root=root, allowed_names={"custom"})
            with self.assertRaises(SkillLoadError):
                loader.load("custom")
            self.assertFalse((root / "custom" / "SKILL.md").exists())

    def test_content_hash_changes_when_document_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "custom" / "SKILL.md"
            path.parent.mkdir()
            path.write_text(skill_text(body="第一版正文"), encoding="utf-8")
            loader = SkillLoader(root=root, allowed_names={"custom"})
            first = loader.load("custom")
            path.write_text(skill_text(body="第二版正文"), encoding="utf-8")
            second = loader.load("custom")

        self.assertEqual(first.metadata.version, second.metadata.version)
        self.assertNotEqual(first.content_hash, second.content_hash)

    def test_symlink_escape_is_rejected_when_supported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "skills"
            outside = Path(directory) / "outside"
            root.mkdir()
            outside.mkdir()
            (outside / "SKILL.md").write_text(skill_text(), encoding="utf-8")
            try:
                os.symlink(outside, root / "custom", target_is_directory=True)
            except OSError as error:
                self.skipTest(f"当前 Windows 环境不允许创建目录符号链接: {error}")
            with self.assertRaises(SkillLoadError):
                SkillLoader(root=root, allowed_names={"custom"}).load("custom")


if __name__ == "__main__":
    unittest.main(verbosity=2)
