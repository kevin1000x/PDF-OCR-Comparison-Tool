import unittest

from voucher_fields import compare_fields, voucher_identity


def voucher(debit, credit=None):
    return (
        "记账凭证\n核算单位：星海科技有限公司\n2026年04月12日\n"
        f"凭证号：记字第0038号\n借方金额：{debit}\n贷方金额：{credit or debit}"
    )


class FieldComparisonTests(unittest.TestCase):
    def test_demo_difference_and_evidence(self):
        result = compare_fields(voucher("12890.00"), voucher("12,800.00"))
        self.assertEqual(result.status, "金额差异")
        self.assertEqual((result.source_amount, result.reference_amount, result.difference),
                         ("12890.00", "12800.00", "+90.00"))
        self.assertIn("12,800.00", result.details)
        self.assertIn("+90.00", result.details)

    def test_unbalanced_voucher_is_not_a_match(self):
        result = compare_fields(voucher("12890", "12800"), voucher("12890"))
        self.assertEqual(result.status, "字段冲突")
        self.assertEqual(result.difference, "")
        self.assertIn("贷方金额", result.details)

    def test_full_width_digits_whitespace_and_yuan(self):
        source = "借 方 金 额：￥１２，８００．０\n贷方金额\n12800.00元"
        result = compare_fields(source, "借方金额: 12800 贷方金额:12800")
        self.assertEqual(result.status, "金额一致")
        self.assertEqual(result.difference, "0.00")
        self.assertIn("１２，８００．０", result.details)

    def test_invoice_totals_and_negative_values(self):
        result = compare_fields("价税合计（小写）：￥-1,200.01", "价税合计(小写): -1200元")
        self.assertEqual((result.status, result.difference), ("金额差异", "-0.01"))
        self.assertEqual(compare_fields("金额：0.00", "金额：0").status, "金额一致")

    def test_only_compare_same_basis(self):
        gross = "价税合计（小写）：100"
        for amount in ("付款金额：100", "金额：100", "合计金额：100", voucher("100")):
            with self.subTest(amount=amount):
                result = compare_fields(amount, gross)
                self.assertEqual(result.status, "待复核")
                self.assertEqual(result.difference, "")

    def test_dont_infer_amounts_or_use_malformed_prefixes(self):
        for value in ("", "发票号：100", "2026年04月12日", "未税金额：100", "￥100",
                      "金额：100.000", "金额：1,00", "金额：100.0O", "金额：100,00.00",
                      "金额：100 000", "金额：100万", "金额：100%", "金额：100 USD",
                      "单位：万元\n金额：100", "币种：美元\n金额：100", "金额：1O0",
                      "金额：100.00\n金额：100.00", "金额：100\n金额：120",
                      "金额：100\n贷方金额：?", "金额：100.00\n付款金额：100"):
            with self.subTest(value=value):
                result = compare_fields(value, "金额：100")
                self.assertEqual(result.status, "待复核")
                self.assertEqual(result.difference, "")

    def test_same_role_conflicts_override_equal_amounts(self):
        for left, right in [
            ("发票号码：00001234", "发票号：00001235"),
            ("凭证号：记字第0038号", "凭证字号：记字第0039号"),
            ("开票日期：2026年4月12日", "开票日期：2026-04-13"),
            ("销售方名称：甲公司", "销售方名称：乙公司"),
            ("核算单位：星海科技有限公司", "核算单位：晨星科技有限公司"),
        ]:
            with self.subTest(left=left):
                result = compare_fields(f"{left} 金额：123.00", f"{right} 金额：123")
                self.assertEqual(result.status, "字段冲突")
                self.assertIn(left.split("：")[1], result.details)
                self.assertIn(right.split("：")[1], result.details)

    def test_compare_only_like_roles_and_real_dates(self):
        result = compare_fields("购买方名称：甲公司 开票日期：2026年4月12日 金额：10",
                                "销售方名称：乙公司 开票日期：2026/04/12 金额：10")
        self.assertEqual(result.status, "金额一致")
        self.assertEqual(compare_fields("开票日期：2026-13-01 金额：10",
                                        "开票日期：2026-04-01 金额：10").status, "待复核")

    def test_multiple_invoice_numbers_not_silently_dropped(self):
        result = compare_fields("发票号码：001\n发票号码：002\n价税合计：100",
                                "发票号码：001\n价税合计：100")
        self.assertEqual(result.status, "待复核")

    def test_both_amount_and_number_conflicts_are_visible(self):
        result = compare_fields("发票号：001 价税合计：12", "发票号：002 价税合计：13")
        self.assertEqual(result.status, "金额差异")
        self.assertIn("001", result.details)
        self.assertIn("002", result.details)
        self.assertIn("-1.00", result.details)

    def test_currency_declarations(self):
        for unit in ("人民币", "CNY", "元", "RMB"):
            text = f"币种：{unit} 金额：100.00"
            self.assertEqual(compare_fields(text, text).status, "金额一致")
        for text in ("币种：瑞郎 金额：100", "金额：100 角", "金额：100\n200",
                     "发票号码：OOOO 金额：100", "金额：100\n￥100",
                     "发票号码：1234 5678 金额：100"):
            self.assertEqual(compare_fields(text, text).status, "待复核", text)

    def test_accounting_entity_prefix_is_not_a_monetary_unit(self):
        for name in ("万星合成公司", "千舟合成企业", "亿辰合成集团", "分海合成商行", "角度合成公司"):
            with self.subTest(name=name):
                source = voucher("12890").replace("星海科技有限公司", name)
                reference = source.replace("12890", "12800").replace("核算单位", "核 算 单 位")
                self.assertEqual(voucher_identity(source), (name, "2026-04-12", "记字第0038号"))
                self.assertEqual(voucher_identity(source), voucher_identity(reference))
                result = compare_fields(source, reference)
                self.assertEqual((result.status, result.difference), ("金额差异", "+90.00"))
                self.assertNotIn("币种或金额单位不明确", result.details)
                self.assertEqual(compare_fields(source, source).status, "金额一致")
                self.assertEqual(compare_fields(source, voucher("12890")).status, "字段冲突")

    def test_actual_unit_declarations_are_not_hidden_by_accounting_entity(self):
        source = voucher("12890").replace("星海科技有限公司", "万星合成公司")
        for unit in ("单位：万", "单 位：分", "单位：万元", "计量单位：角",
                     "货币单位：千元", "单位：亿", "币种：美元"):
            for text in (unit + "\n" + source, source + "\n" + unit):
                with self.subTest(text=text):
                    result = compare_fields(text, source.replace("12890", "12800"))
                    self.assertEqual((result.status, result.difference), ("待复核", ""))
                    self.assertIn("币种或金额单位不明确", result.details)
        for text in ("单 位：分", "核算单位：分", "核算单位：万元", "单位：千",
                     "核算单位：万圆", "核算单位：千万", "核算单位：万星公司\n核算单位：分"):
            page = text + "\n金额：100"
            result = compare_fields(page, page)
            self.assertEqual((result.status, result.difference), ("待复核", ""), text)

    def test_ambiguous_accounting_unit_must_not_be_assumed_to_be_a_company(self):
        for unit in ("万人民币", "千人 民 币", "分币", "万日币", "角钱", "万块", "千万", "万星"):
            with self.subTest(unit=unit):
                text = f"核算单位：{unit}\n金额：100"
                result = compare_fields(text, "单位：元\n金额：100")
                self.assertEqual((result.status, result.difference), ("待复核", ""))
                self.assertIn("币种或金额单位不明确", result.details)

    def test_standalone_voucher_date_conflict(self):
        source = voucher("123")
        self.assertEqual(compare_fields(source, source.replace("12日", "13日")).status,
                         "字段冲突")

    def test_explicit_invoice_numerals(self):
        result = compare_fields("价税合计（大写）：壹佰元整（小写）￥100.00",
                                "价税合计（小写）￥101.00")
        self.assertEqual(result.status, "金额差异")

    def test_uppercase_cross_check_preserves_exact_yuan_and_fen(self):
        for upper, amount in (
            ("零元整", "0.00"), ("人民币壹佰元正", "100.00"), ("零元伍分", "0.05"),
            ("壹佰圆伍角整", "100.50"), ("壹佰元零壹分", "100.01"),
            ("壹万贰仟捌佰玖拾元伍角陆分", "12,890.56"),
            ("壹亿零壹万零壹元整", "100010001.00"), ("负壹拾元贰角", "-10.20"),
        ):
            with self.subTest(upper=upper):
                text = f"价税合计（大写）：{upper}\n（小写）￥{amount}"
                result = compare_fields(text, f"价税合计：{amount}")
                self.assertEqual((result.status, result.difference), ("金额一致", "0.00"))

    def test_contradictory_capitals_on_either_page_cannot_be_agreement(self):
        wrong = "价税合计（大写）壹仟元整（小写）￥100.00"
        right = "价税合计（大写）壹佰元整（小写）￥100.00"
        for left, right_page, sides in ((wrong, right, ["待核"]), (right, wrong, ["参照"]),
                                        (wrong, wrong, ["待核", "参照"])):
            with self.subTest(sides=sides):
                result = compare_fields(left, right_page)
                self.assertEqual((result.status, result.difference), ("字段冲突", "0.00"))
                for side in sides:
                    self.assertIn(side + "页价税合计大小写金额不一致", result.details)
                self.assertIn("壹仟元整", result.details)
                self.assertIn("1000.00", result.details)
                self.assertEqual((result.source_amount, result.reference_amount), ("100.00", "100.00"))

    def test_uppercase_conflict_and_numeric_difference_are_both_visible(self):
        wrong = "价税合计（大 写）壹 佰 元 零 壹 分\n（小 写）￥１９０．００"
        result = compare_fields(wrong, "价税合计：100.00")
        self.assertEqual((result.status, result.difference), ("金额差异", "+90.00"))
        self.assertIn("大小写金额不一致", result.details)
        self.assertIn("100.01", result.details)

    def test_ambiguous_capitals_do_not_turn_into_a_guessed_amount(self):
        for upper in ("", "元", "壹佰壹元整", "壹拾佰元整", "壹元整贰", "壹仟零零壹元整",
                      "壹万万元整", "壹佰元伍角贰角", "人民币壹佰圆伍", "壹佰元O角"):
            with self.subTest(upper=upper):
                result = compare_fields(f"价税合计（大写）{upper}（小写）100", "价税合计：100")
                self.assertEqual(result.status, "待复核")
                self.assertIn("大写金额", result.details)
        # No number is inferred from capital text alone.
        result = compare_fields("价税合计（大写）壹佰元整", "价税合计：100")
        self.assertEqual((result.status, result.source_amount, result.difference), ("待复核", "", ""))

    def test_same_page_warning_does_not_change_retrieval_or_currency_rules(self):
        header = "记账凭证\n核算单位：甲公司\n凭证日期：2026-05-01\n凭证号：0001\n"
        for upper in ("壹仟元整", "壹佰壹元整"):
            item = f"价税合计（大写）{upper}（小写）100"
            self.assertEqual(voucher_identity(header + item), ("甲公司", "2026-05-01", "0001"))
            result = compare_fields("币种：美元\n" + item, "价税合计：100")
            self.assertEqual((result.status, result.difference), ("待复核", ""))

    def test_repeated_or_reversed_amount_markers_do_not_select_the_first_number(self):
        first = "价税合计（大写）壹佰元整（小写）100.00"
        for text in (first + "\n（小写）200.00", first + "\n（大写）壹仟元整",
                     "价税合计（小写）100.00\n（大写）壹仟元整",
                     "价税合计（大写）壹佰元整；实际付款（小写）100.00",
                     "价税合计（大写）壹佰元整\n实际付款（小写）100.00"):
            for other in ("90", "100"):
                with self.subTest(text=text, other=other):
                    result = compare_fields(text, "价税合计：" + other)
                    self.assertEqual((result.status, result.difference), ("待复核", ""))

    def test_spaces_inside_uppercase_are_not_a_currency_unit_override(self):
        source = "价税合计（大写）壹 万 元 整（小写）100.00"
        result = compare_fields(source, "价税合计：90")
        self.assertEqual((result.status, result.difference), ("金额差异", "+10.00"))
        self.assertIn("10000.00", result.details)
        for prefix in ("单位：万元\n", "币种：美元\n"):
            result = compare_fields(prefix + source, "价税合计：90")
            self.assertEqual((result.status, result.difference), ("待复核", ""))

    def test_ambiguous_ocr_suffixes(self):
        for text in ("金额:100 元1角", "金额:100 单位:万", "金额:100。20",
                     "发票号码：12OO\n金额：100"):
            self.assertEqual(compare_fields(text, text).status, "待复核", text)

    def test_party_comparison_does_not_truncate_at_first_space(self):
        result = compare_fields("销售方名称：星海 科技有限公司 金额：100",
                                "销售方名称：星海 广告有限公司 金额：100")
        self.assertEqual(result.status, "字段冲突")

    def test_large_values_preserve_cents(self):
        result = compare_fields("金额：999999999999999999.99", "金额：999999999999999999.98")
        self.assertEqual(result.difference, "+0.01")

    def test_missing_split_and_renamed_identifiers(self):
        for other in ("发票号码：1234\n5678", "发票号码：1234", ""):
            self.assertNotEqual(compare_fields("发票号码：1234\n5679\n金额：100",
                                               other + "\n金额：100").status, "金额一致")
        self.assertEqual(compare_fields("发票号码：12345678\n金额：100",
                                        "发票编号：12345679\n金额：100").status, "字段冲突")
        self.assertEqual(compare_fields("凭证号：0001\n金额：100", "金额：100").status, "待复核")

    def test_foreign_suffixes(self):
        for currency in ("韩元", "瑞郎", "卢布", "新台币", "SGD", "KRW", "泰铢"):
            self.assertEqual(compare_fields("金额：100 " + currency, "金额：100").status,
                             "待复核", currency)

    def test_voucher_date_aliases_do_not_hide_cross_month_reuse(self):
        source = voucher("123")
        reference = source.replace("2026年04月12日", "凭证日期：2026年05月12日")
        self.assertEqual(compare_fields(source, reference).status, "待复核")

    def test_same_voucher_number_requires_a_common_period(self):
        page = "凭证号：记字第0001号\n借方金额：100\n贷方金额：100"
        dated = "凭证日期：2026年04月12日\n" + page
        for left, right in (
            (page, page), (page, dated), (dated, page),
            ("开票日期：2026-04-12\n" + page, "开票日期：2026-04-12\n" + page),
            ("记账日期：2026-05-12\n" + dated, "记账日期：2026-05-12\n" + dated),
        ):
            with self.subTest(left=left, right=right):
                result = compare_fields(left, right)
                self.assertEqual((result.status, result.difference), ("待复核", "0.00"))
                self.assertIn("核实期间", result.details)
        self.assertEqual(compare_fields(dated, "记账日期：2026-04-12\n" + page).status,
                         "金额一致")

    def test_missing_voucher_dates_do_not_hide_a_difference(self):
        page = "凭证号：0001\n金额：100"
        result = compare_fields(page, "凭证号：0001\n金额：90")
        self.assertEqual((result.status, result.difference), ("金额差异", "+10.00"))
        self.assertIn("核实期间", result.details)

    def test_qualified_amounts_and_unrecognized_foreign_units(self):
        for first, second in (("未付款金额：120", "已付款金额：120"),
                              ("本次付款金额：120", "累计付款金额：150"),
                              ("金额：100 VND", "金额：100"),
                              ("合计金额：100 NZD", "合计金额：100")):
            self.assertEqual(compare_fields(first, second).status, "待复核", first)
