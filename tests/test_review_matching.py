import unittest

from content_matcher import ContentMatcher, PageFeatures, VoucherGroupMatcher
from voucher_grouper import VoucherGrouper, VoucherGroup


def page(amount, path="原凭证.pdf", number=1, declaration=""):
    text = (
        "记账凭证\n核算单位：星海科技有限公司\n2026年04月12日\n凭证号：记字第0038号 "
        f"{declaration} 摘要：支付三月份办公用品采购款 会计科目：管理费用—办公费 "
        f"借方金额：{amount}.00 贷方金额：{amount}.00 制单：张三 复核：李四 出纳：王五"
    )
    return PageFeatures(path, number, text, "凭证", confidence=.99)


class ReviewMatchingTests(unittest.TestCase):
    def match(self, group, *refs):
        index = ContentMatcher({})
        index.build_reference_index(list(refs))
        return VoucherGroupMatcher(index).match_group(group)

    def test_high_similarity_is_not_approval(self):
        result = self.match(VoucherGroup(page(12890)), page(12800))
        self.assertGreater(result.similarity, .95)
        self.assertEqual(result.match_status, "金额差异")
        self.assertEqual(result.difference, "+90.00")

    def test_single_dated_candidate_with_equal_amounts(self):
        result = self.match(VoucherGroup(page(12800)), page(12800))
        self.assertEqual(result.match_status, "金额一致")

    def test_declared_attachments_without_grouped_pages_require_review(self):
        for label in ("附单据数：2张", "附件张数：２", "附 单 据 ：\n２ 张", "附件：2张",
                      "附件：2张\n2026年1月1日", "附：2 张"):
            with self.subTest(label=label):
                source = page(12800, declaration=label)
                result = self.match(VoucherGroup(source), page(12800, declaration=label))
                self.assertGreater(result.similarity, .99)
                self.assertEqual((result.match_status, result.difference), ("待复核", "0.00"))
                self.assertIn("未归组到附件页", result.explanation)
                self.assertEqual(result.attachment_review.declared_count, 2)

    def test_unclear_counts_are_not_treated_as_zero(self):
        for label in ("附件张数：", "附单据数：O张", "附件数：0.5张", "附件张数：0 2张",
                      "附单据数：0张\n附件张数：1", "附件张数：0O", "附件张数：-1",
                      "附件：0 1张", "附件：两张", "附单据数：0 张1", "附件张数：0\n2张",
                      "附件张数：0 - 1张", "附件数：0 / 2 张", "附单据数：0 Ｏ 张",
                      "附件：0 至 2 张", "附件：I张", "附件：待定 张",
                      "附件张数：0\n至 2 张", "附件：0 张1", "附单据数：0\nＯ 张"):
            with self.subTest(label=label):
                source = page(100, declaration=label)
                result = self.match(VoucherGroup(source), page(100, declaration=label))
                self.assertEqual(result.match_status, "待复核")
                self.assertIn("附件张数不明确", result.explanation)
                self.assertIsNone(result.attachment_review.declared_count)

    def test_only_explicit_source_declarations_trigger_missing_page_warning(self):
        for label in ("", "附单据数：０张", "附件张数：0", "详见附件清单", "摘要：购买附件2张",
                      "附件数据备份费", "附件数字化服务费", "附件1 张三签收"):
            with self.subTest(label=label):
                result = self.match(VoucherGroup(page(100, declaration=label)),
                                    page(100, declaration="附件张数：1"))
                self.assertEqual(result.match_status, "金额一致")
                self.assertIsNone(result.attachment_review)

    def test_attachment_warning_does_not_hide_other_findings(self):
        group = VoucherGroup(page(12890, declaration="附单据数：1张"))
        other = page(12890)
        other.text = other.text.replace("0038", "0039")
        for ref, expected in ((page(12800), "金额差异"), (other, "字段冲突"),
                              (PageFeatures("x", 1, "采购合同", ""), "未找到")):
            with self.subTest(expected=expected):
                result = self.match(group, ref)
                self.assertEqual(result.match_status, expected)
                self.assertIn("未归组到附件页", result.explanation)

    def test_grouped_page_never_proves_attachment_completeness(self):
        attachment = PageFeatures("扫描.pdf", 2, "报销清单", "")
        for label, count in (("", None), ("附件张数：0", 0), ("附件张数：1", 1)):
            with self.subTest(label=label):
                source = page(100, "扫描.pdf", declaration=label)
                result = self.match(VoucherGroup(source, [attachment]), page(100, declaration=label))
                self.assertEqual(result.match_status, "待复核")
                self.assertEqual(result.attachment_review.declared_count, count)
                self.assertIn("已归组 1 页", result.explanation)

    def test_attachment_cannot_replace_voucher(self):
        attachment = PageFeatures("扫描.pdf", 2, "采购合同" * 60, "")
        group = VoucherGroup(page(12890), [attachment])
        result = self.match(group, attachment, page(12800))
        self.assertEqual(result.target_file, "原凭证.pdf")
        self.assertEqual(result.match_status, "金额差异")
        self.assertEqual(self.match(group, page(12890)).match_status, "待复核")

    def test_tie_and_repeat_require_review(self):
        group = VoucherGroup(page(12890))
        result = self.match(group, page(12890), page(12890, "另一份.pdf"))
        self.assertEqual(result.match_status, "待复核")
        self.assertIn("另一份.pdf", result.match_details)
        index = ContentMatcher({})
        index.build_reference_index([page(12890)])
        matcher = VoucherGroupMatcher(index)
        results = matcher.match_groups([group, VoucherGroup(page(12890, "其他.pdf"))])
        self.assertEqual([r.match_status for r in results], ["待复核"] * 2)

    def test_no_candidate(self):
        result = self.match(VoucherGroup(page(12890)), PageFeatures("x", 1, "采购合同", ""))
        self.assertEqual(result.match_status, "未找到")

    def test_unassigned_pages_not_dropped_or_marked_equal(self):
        cover = PageFeatures("原凭证.pdf", 1, "封面 价税合计（小写）：800.00", "", confidence=.99)
        groups = VoucherGrouper().group_pages([cover, page(800, number=2)])
        self.assertEqual([g.voucher_page_num for g in groups], [1, 2])
        self.assertEqual(self.match(groups[0], cover).match_status, "待复核")

    def test_same_amount_distractor_does_not_override_voucher_number(self):
        def voucher(number, amount, path):
            return PageFeatures(path, 1, "记账凭证\n核算单位：甲企业\n2026年01月06日\n"
                                f"凭证号：记字第{number}号\n摘要：购买办公用品\n"
                                f"借方金额：{amount}.00\n贷方金额：{amount}.00", "凭证", confidence=.99)
        source = VoucherGroup(voucher("0001", 12890, "扫描.pdf"))
        actual = voucher("0001", 12800, "正确.pdf")
        distractor = voucher("0002", 12890, "相似.pdf")
        result = self.match(source, distractor, actual)
        self.assertEqual(result.target_file, "正确.pdf")
        self.assertEqual(result.match_status, "金额差异")
        self.assertIn("相似.pdf", result.match_details)

    def test_unknown_confidence_cannot_be_accepted(self):
        for confidence in (None, float('nan'), 0.1):
            source = page(800)
            source.confidence = confidence
            ref = page(800)
            ref.confidence = .99
            self.assertEqual(self.match(VoucherGroup(source), ref).match_status, "待复核")

    def test_identical_unit_date_and_id_can_retrieve_below_cutoff(self):
        common = "记账凭证\n核算单位：甲企业\n2026年01月06日\n凭证号：记字第0128号\n"
        ref = PageFeatures("ref", 1, common + "借方金额：100\n" + "合同" * 80, "凭证")
        source = PageFeatures("source", 1, common + "借方金额：190\n" + "其他" * 80, "凭证")
        result = self.match(VoucherGroup(source), ref)
        self.assertLess(result.similarity, .6)
        self.assertEqual((result.match_status, result.difference), ("金额差异", "+90.00"))
        ref.text = ref.text.replace('01月', '02月')
        self.assertEqual(self.match(VoucherGroup(source), ref).match_status, "未找到")
