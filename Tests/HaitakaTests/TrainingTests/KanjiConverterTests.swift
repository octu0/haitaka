import XCTest
@testable import Haitaka

/// The mecari pronunciation model the converter reads (.tmp/mecari/models/mecari_prons.bin); tests skip when it is not there.
func readingConverter() throws -> KanjiConverter {
    let path = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        .deletingLastPathComponent().appendingPathComponent(".tmp/mecari/models/mecari_prons.bin").path
    try XCTSkipUnless(FileManager.default.fileExists(atPath: path), "mecari model not downloaded")
    return try KanjiConverter(modelPath: path)
}

final class KanjiConverterTests: XCTestCase {
    func testEmptyInput() throws {
        let converter = try readingConverter()
        XCTAssertEqual(converter.convertToHiragana(""), "")
    }

    func testTokenizeIncludesNumberReadings() throws {
        let converter = try readingConverter()
        XCTAssertEqual(converter.convertToHiragana("１４７３年"), "せんよんひゃくななじゅーさんねん")
        XCTAssertEqual(converter.convertToHiragana("２０億円"), "にじゅーおくえん")
    }

    func testNumberNotation() throws {
        let converter = try readingConverter()
        // Thousands separators, decimals and percent signs used to vanish from the reading.
        XCTAssertEqual(converter.convertToHiragana("約3,000マイル"), "やくさんぜんまいる")
        XCTAssertEqual(converter.convertToHiragana("2,400人"), "にせんよんひゃくにん")
        XCTAssertEqual(converter.convertToHiragana("8.5キロ"), "はってんごきろ")
        XCTAssertEqual(converter.convertToHiragana("3.14"), "さんてんいちよん")
        XCTAssertEqual(converter.convertToHiragana("50%"), "ごじゅっぱーせんと")
        XCTAssertEqual(converter.convertToHiragana("26％"), "にじゅーろくぱーせんと")
        // Japanese commas between numbers stay punctuation.
        XCTAssertEqual(converter.convertToHiragana("1、2、3"), "いち、に、さん")
    }

    // MARK: - Long-vowel mark restoration and normalization

    func testCombiningMacronRestoration() throws {
        let converter = try readingConverter()

        // Long-vowel marks in katakana loanwords survive conversion.
        XCTAssertEqual(converter.convertToHiragana("マレーシア"), "まれーしあ")
        XCTAssertEqual(converter.convertToHiragana("データ"), "でーた")
        XCTAssertEqual(converter.convertToHiragana("あーあ"), "あーあ")
        XCTAssertEqual(converter.convertToHiragana("コンピューター"), "こんぴゅーたー")
        XCTAssertEqual(converter.convertToHiragana("パーティー"), "ぱーてぃー")
        XCTAssertEqual(converter.convertToHiragana("コーヒー"), "こーひー")
        XCTAssertEqual(converter.convertToHiragana("サーバー"), "さーばー")
        XCTAssertEqual(converter.convertToHiragana("ビール"), "びーる")
    }

    func testWaveDashAndProlongedNormalization() throws {
        let converter = try readingConverter()

        // Wave dash 〜 and full-width tilde ～ become ー; runs collapse to one.
        XCTAssertEqual(converter.convertToHiragana("ら〜めん"), "らーめん")
        XCTAssertEqual(converter.convertToHiragana("ら～めん"), "らーめん")
        XCTAssertEqual(converter.convertToHiragana("う〜ん"), "うーん")
        XCTAssertEqual(converter.convertToHiragana("あ〜〜"), "あー")

        // Half-width ｰ (U+FF70), horizontal bar ― (U+2015), and em dash — (U+2014) become ー.
        XCTAssertEqual(converter.convertToHiragana("らｰめん"), "らーめん")
        XCTAssertEqual(converter.convertToHiragana("あ――"), "あー")
        XCTAssertEqual(converter.convertToHiragana("え——"), "えー")

        XCTAssertEqual(KanjiConverter.kanaOnly("あ〜い～う"), "あーいーう")
        XCTAssertEqual(KanjiConverter.kanaOnly("らｰめん"), "らーめん")
        XCTAssertEqual(KanjiConverter.kanaOnly("あ――"), "あーー")
    }

    func testPronunciationNormalization() throws {
        let converter = try readingConverter()

        // Repeated vowels become a long-vowel mark (spelling follows sound).
        XCTAssertEqual(converter.convertToHiragana("東京"), "とーきょー")
        XCTAssertEqual(converter.convertToHiragana("先生"), "せんせー")
        XCTAssertEqual(converter.convertToHiragana("映画"), "えーが")
        XCTAssertEqual(converter.convertToHiragana("大きい"), "おーきー")
        XCTAssertEqual(converter.convertToHiragana("おじいさん"), "おじーさん")
        XCTAssertEqual(converter.convertToHiragana("おばあさん"), "おばーさん")
        XCTAssertEqual(converter.convertToHiragana("氷"), "こーり")
        XCTAssertEqual(converter.convertToHiragana("空気"), "くーき")
        // Verb-final う stays a vowel.
        XCTAssertEqual(converter.convertToHiragana("思う"), "おもう")
        XCTAssertEqual(converter.convertToHiragana("買う"), "かう")
        // Particles and historical kana spelling.
        XCTAssertEqual(converter.convertToHiragana("これは水を飲む"), "これわみずおのむ")
        XCTAssertEqual(converter.convertToHiragana("東京へ行く"), "とーきょーえいく")
        XCTAssertEqual(converter.convertToHiragana("続く"), "つずく")
        // を, ぢ, and づ never appear in the vocabulary.
        XCTAssertFalse(converter.convertToHiragana("鼻血を出す").contains("ぢ"))
    }

    func testAlphabetTokenProtectionAndBilingualSeed() throws {
        let converter = try readingConverter()

        // Common tech terms and loanwords get proper kana readings, not letter-by-letter ones (いぷほね, あっぷれ).
        let tokens = converter.tokenize("iPhone")
        XCTAssertEqual(tokens.count, 1)
        XCTAssertEqual(tokens.first?.surface, "iPhone")
        XCTAssertEqual(tokens.first?.reading, "あいふぉん")

        let appleTokens = converter.tokenize("Apple")
        XCTAssertEqual(appleTokens.count, 1)
        XCTAssertEqual(appleTokens.first?.surface, "Apple")
        XCTAssertEqual(appleTokens.first?.reading, "あっぷる")

        let googleTokens = converter.tokenize("Google")
        XCTAssertEqual(googleTokens.first?.reading, "ぐーぐる")

        let aiTokens = converter.tokenize("AI")
        XCTAssertEqual(aiTokens.first?.reading, "えーあい")

        let pcTokens = converter.tokenize("PC")
        XCTAssertEqual(pcTokens.first?.reading, "ぴーしー")

        let wifiTokens = converter.tokenize("WiFi")
        XCTAssertEqual(wifiTokens.first?.reading, "わいふぁい")

        let wifiHyphenTokens = converter.tokenize("Wi-Fi")
        XCTAssertEqual(wifiHyphenTokens.first?.surface, "Wi-Fi")
        XCTAssertEqual(wifiHyphenTokens.first?.reading, "わいふぁい")
        XCTAssertEqual(converter.convertToHiragana("Wi-Fi"), "わいふぁい")

        XCTAssertEqual(converter.convertToHiragana("OpenAI"), "おーぷんえーあい")


        // Uppercase acronyms are spelled out letter by letter.
        let gpuTokens = converter.tokenize("GPU")
        XCTAssertEqual(gpuTokens.first?.reading, "じーぴーゆー")

        let sdkTokens = converter.tokenize("SDK")
        XCTAssertEqual(sdkTokens.first?.reading, "えすでぃーけー")

        // Words outside the dictionary are spelled in kana by the foreign-word model.
        XCTAssertEqual(converter.convertToHiragana("unknownfoobar"), "あんのーんふーばー")

        let mixed = converter.convertToHiragana("iPhoneとMacBookを使って作業する")
        XCTAssertEqual(mixed, "あいふぉんとまっくぶっくおつかってさぎょーする")
    }

    // MARK: - Edge cases and unusual input

    func testPhase2EdgeCasesAndExtremeInputs() throws {
        let converter = try readingConverter()

        XCTAssertTrue(converter.tokenize("").isEmpty)
        XCTAssertEqual(converter.convertToHiragana(""), "")

        // Wave dashes and prolonged marks only.
        XCTAssertEqual(converter.convertToHiragana("〜〜〜"), "")
        XCTAssertEqual(converter.convertToHiragana("あ〜〜〜〜"), "あー")

        // Full-width Latin letters.
        let fullwidthTokens = converter.tokenize("ｉＰｈｏｎｅ")
        XCTAssertEqual(fullwidthTokens.first?.reading, "あいふぉん")

        // Case variations.
        let upperIPhone = converter.tokenize("IPHONE")
        XCTAssertEqual(upperIPhone.first?.reading, "あいふぉん")

        let lowerApple = converter.tokenize("apple")
        XCTAssertEqual(lowerApple.first?.reading, "あっぷる")

        // Single letters.
        let singleA = converter.tokenize("A")
        XCTAssertEqual(singleA.first?.reading, "えー")
        let singleZ = converter.tokenize("Z")
        XCTAssertEqual(singleZ.first?.reading, "ぜっと")

        // Unknown uppercase acronym.
        let unknownAcronym = converter.tokenize("XYZ")
        XCTAssertEqual(unknownAcronym.first?.reading, "えっくすわいじー")

        // Digits, English, long-vowel marks, and wave dashes combined.
        let complexText = "iPhone 15の価格は１４万円〜１５万円です。"
        let hira = converter.convertToHiragana(complexText)
        XCTAssertEqual(hira, "あいふぉんじゅーごのかかくわじゅーよんまんえんからじゅーごまんえんです。")

        // Wi-Fi with full-width hyphens and various dashes.
        let fullwidthWifi = converter.tokenize("Ｗｉ－Ｆｉ")
        XCTAssertEqual(fullwidthWifi.first?.reading, "わいふぁい")
        XCTAssertEqual(converter.convertToHiragana("Ｗｉ－Ｆｉ"), "わいふぁい")

        let enDashWifi = converter.tokenize("Wi–Fi")
        XCTAssertEqual(enDashWifi.first?.reading, "わいふぁい")
        XCTAssertEqual(converter.convertToHiragana("Wi–Fi"), "わいふぁい")

        let emDashWifi = converter.tokenize("Wi—Fi")
        XCTAssertEqual(emDashWifi.first?.reading, "わいふぁい")
        XCTAssertEqual(converter.convertToHiragana("Wi—Fi"), "わいふぁい")

        let barWifi = converter.tokenize("Wi―Fi")
        XCTAssertEqual(barWifi.first?.reading, "わいふぁい")
        XCTAssertEqual(converter.convertToHiragana("Wi―Fi"), "わいふぁい")

        // Mirrativ reading derived from the seed vocabulary.
        let mirrativTokens = converter.tokenize("Mirrativ")
        XCTAssertEqual(mirrativTokens.first?.reading, "みらてぃぶ")
        XCTAssertEqual(converter.convertToHiragana("Mirrativ"), "みらてぃぶ")

        // Hyphens joining Latin words and acronyms.
        XCTAssertEqual(converter.convertToHiragana("e-スポーツ"), "いーすぽーつ")

        XCTAssertEqual(converter.convertToHiragana("Ｘ－Ｙ－Ｚ"), "えっくすわいぜっと")
    }

    func testTokenizerReadingFixes() throws {
        let converter = try readingConverter()
        // Digits joined to kanji are read apart instead of as Chinese (ふぁーん).
        XCTAssertEqual(converter.convertToHiragana("1番"), "いちばん")
        // Lists of numbers keep the numbers.
        XCTAssertEqual(converter.convertToHiragana("1,2,3"), "いち、に、さん")
        // 今日 alone, 三日月, 位 after a number.
        XCTAssertEqual(converter.convertToHiragana("私、今日、オール"), "わたし、きょー、おーる")
        XCTAssertEqual(converter.convertToHiragana("三日月"), "みかずき")
        XCTAssertEqual(converter.convertToHiragana("3位"), "さんい")
        XCTAssertEqual(converter.convertToHiragana("何位まで"), "なんいまで")
        // Months after any number.
        XCTAssertEqual(converter.convertToHiragana("2月"), "にがつ")
        XCTAssertEqual(converter.convertToHiragana("10月と11月と12月"), "じゅーがつとじゅーいちがつとじゅーにがつ")
        XCTAssertEqual(converter.convertToHiragana("4月"), "しがつ")
        XCTAssertEqual(converter.convertToHiragana("いつのって、11月。"), "いつのって、じゅーいちがつ。")
        XCTAssertEqual(converter.convertToHiragana("この3日間"), "このみっかかん")
        XCTAssertEqual(converter.convertToHiragana("34人目"), "さんじゅーよにんめ")
        XCTAssertEqual(converter.convertToHiragana("21人"), "にじゅーいちにん")
        // Readings the tokenizer picks against speech.
        XCTAssertEqual(converter.convertToHiragana("おはよ、何それ"), "おはよ、なにそれ")
        XCTAssertEqual(converter.convertToHiragana("お疲れ様"), "おつかれさま")
        XCTAssertEqual(converter.convertToHiragana("うしも行ったな"), "うしもいったな")
        XCTAssertEqual(converter.convertToHiragana("実験を行った"), "じっけんおおこなった")
        XCTAssertEqual(converter.convertToHiragana("それはー、現場"), "それわー、げんば")
        // A small vowel after the same vowel is a stretch.
        XCTAssertEqual(converter.convertToHiragana("すごぉい、なぁ"), "すごーい、なー")
        XCTAssertEqual(converter.convertToHiragana("ファン"), "ふぁん")
    }

    func testReadingOverrides() throws {
        let converter = try readingConverter()
        // Readings mecari gets wrong (reviewedReadings), also when it splits a word (雑 + 談).
        XCTAssertEqual(converter.convertToHiragana("いつも昼間配信してる"), "いつもひるまはいしんしてる")
        XCTAssertEqual(converter.convertToHiragana("内野席の屋根"), "ないやせきのやね")
        XCTAssertEqual(converter.convertToHiragana("今、雑談の難しさ"), "いま、ざつだんのむずかしさ")
        XCTAssertEqual(converter.convertToHiragana("結局、あの後、2時まで"), "けっきょく、あのあと、にじまで")
        XCTAssertEqual(converter.convertToHiragana("さすがにこの後は行っちゃう"), "さすがにこのあとわいっちゃう")
        XCTAssertEqual(converter.convertToHiragana("雑巾と雑談"), "ぞーきんとざつだん")
        // Spoken readings in context (皆 is みんな in speech).
        XCTAssertEqual(converter.convertToHiragana("私は皆と日本へ行く"), "わたしわみんなとにほんえいく")
        XCTAssertEqual(converter.convertToHiragana("駅に一晩泊めてくれた"), "えきにひとばんとめてくれた")
        XCTAssertEqual(converter.convertToHiragana("一晩中"), "ひとばんじゅー")
        XCTAssertEqual(converter.convertToHiragana("一番いい"), "いちばんいー")
        XCTAssertEqual(converter.convertToHiragana("皆さん、明日と一昨日"), "みなさん、あしたとおととい")
        XCTAssertEqual(converter.convertToHiragana("そういうことだと言う"), "そーゆーことだとゆー")
        XCTAssertEqual(converter.convertToHiragana("言いました"), "いーました")
        // Compound words are merged.
        XCTAssertEqual(converter.convertToHiragana("お母さんとお父さんとお兄さんとお姉さん"), "おかーさんとおとーさんとおにーさんとおねーさん")
        XCTAssertEqual(converter.convertToHiragana("木曜日と日曜日"), "もくよーびとにちよーび")
        XCTAssertEqual(converter.convertToHiragana("世界中"), "せかいじゅー")
        // 人 after a country name reads じん; after a numeral it reads にん.
        XCTAssertEqual(converter.convertToHiragana("日本人とフランス人と外国人"), "にほんじんとふらんすじんとがいこくじん")
        XCTAssertEqual(converter.convertToHiragana("3人と何人"), "さんにんとなんにん")
        // 何 reads なに before a particle or verb, なん before a counter or で.
        XCTAssertEqual(converter.convertToHiragana("何が何を何してる"), "なにがなにおなにしてる")
        XCTAssertEqual(converter.convertToHiragana("何で何回"), "なんでなんかい")
        XCTAssertEqual(converter.convertToHiragana("何か"), "なにか")
        // 良い and 得る, 下 under a thing (した), and readings before particles (他の -> ほかの, 数は -> かずは).
        XCTAssertEqual(converter.convertToHiragana("良い天気"), "いーてんき")
        XCTAssertEqual(converter.convertToHiragana("机の下に"), "つくえのしたに")
        XCTAssertEqual(converter.convertToHiragana("米を炊く"), "こめおたく")
        XCTAssertEqual(converter.convertToHiragana("他の人と他に"), "ほかのひととほかに")
        XCTAssertEqual(converter.convertToHiragana("その数は"), "そのかずわ")
        XCTAssertEqual(converter.convertToHiragana("数か月"), "すーかげつ")
        // Rendaku after a noun; unchanged after words ending in kana (この, 深い).
        XCTAssertEqual(converter.convertToHiragana("ビル作りと多摩川"), "びるずくりとたまがわ")
        XCTAssertEqual(converter.convertToHiragana("ゲーム好きと腕時計と十時頃"), "げーむずきとうでどけーとじゅーじごろ")
        XCTAssertEqual(converter.convertToHiragana("この通り、深い川"), "このとーり、ふかいかわ")
    }

    func testCounterSandhi() throws {
        let converter = try readingConverter()
        // Gemination and p-sound changes (same for Arabic and kanji numerals).
        XCTAssertEqual(converter.convertToHiragana("1本10本100回1週間"), "いっぽんじゅっぽんひゃっかいいっしゅーかん")
        XCTAssertEqual(converter.convertToHiragana("一杯六杯八匹十分"), "いっぱいろっぱいはっぴきじゅっぷん")
        XCTAssertEqual(converter.convertToHiragana("1か月1キロ10ページ"), "いっかげついちきろじゅっぺーじ")
        // After ん, counters voice (本, 杯, 匹) or take the p-sound (分, 歩, 発).
        XCTAssertEqual(converter.convertToHiragana("3本三杯何本千本3分三歩"), "さんぼんさんばいなんぼんせんぼんさんぷんさんぽ")
        // 4, 7, and 9 do not change.
        XCTAssertEqual(converter.convertToHiragana("4本7本9本"), "よんほんななほんきゅーほん")
        // 6 and 100 geminate only before k- and h-row counters.
        XCTAssertEqual(converter.convertToHiragana("六冊百冊六回"), "ろくさつひゃくさつろっかい")
        // h-row loanword units do not geminate.
        XCTAssertEqual(converter.convertToHiragana("1ヘクタール"), "いちへくたーる")
        // Counters whose reading depends on the number.
        XCTAssertEqual(converter.convertToHiragana("4月4日4時"), "しがつよっかよじ")
        XCTAssertEqual(converter.convertToHiragana("9月10日7時"), "くがつとーかしちじ")
        XCTAssertEqual(converter.convertToHiragana("11日20日24日"), "じゅーいちにちはつかにじゅーよっか")
        XCTAssertEqual(converter.convertToHiragana("1人2人4人3人"), "ひとりふたりよにんさんにん")
        XCTAssertEqual(converter.convertToHiragana("1つ3つ4つ8つ"), "ひとつみっつよっつやっつ")
        // 位置 is not a numeral, so it does not geminate.
        XCTAssertEqual(converter.convertToHiragana("位置確認"), "いちかくにん")
    }

    func testPunctuationIsKeptAndNormalized() throws {
        let converter = try readingConverter()
        // The four marks survive, variants fold into them, runs collapse, and a leading mark is dropped.
        XCTAssertEqual(converter.convertToHiragana("はい。そう、そう！え?"), "はい。そー、そー！え？")
        XCTAssertEqual(converter.convertToHiragana("うん,でも.ね!"), "うん、でも。ね！")
        XCTAssertEqual(converter.convertToHiragana("。。え、、、ねえ。"), "え、ねー。")
        XCTAssertEqual(converter.convertToHiragana("「起きてるんかい!」"), "おきてるんかい！")
    }

    func testKatakanaLoanwordsKeepEi() throws {
        let converter = try readingConverter()
        // えい lengthens in native words; in katakana loanwords the reading model decides (メイン めいん, メイク めーく).
        XCTAssertEqual(converter.convertToHiragana("映画と英語"), "えーがとえーご")
        XCTAssertEqual(converter.convertToHiragana("メイン衣装とメイク"), "めいんいしょーとめーく")
    }

    func testStretchedOkuriganaAndLongVowelRuns() throws {
        let converter = try readingConverter()
        // 「漢字ー送り仮名」 keeps the kun reading with the stretch after the stem.
        XCTAssertEqual(converter.convertToHiragana("痛ーい"), "いたーい")
        XCTAssertEqual(converter.convertToHiragana("凄ーい、高ーい"), "すごーい、たかーい")
        XCTAssertEqual(converter.convertToHiragana("すごーい"), "すごーい")
        // Runs of 「ー」 collapse to one.
        XCTAssertEqual(converter.convertToHiragana("ありがとうー"), "ありがとー")
        XCTAssertEqual(converter.convertToHiragana("完璧なアート"), "かんぺきなあーと")
        XCTAssertEqual(converter.convertToHiragana("それがいい"), "それがいー")
        XCTAssertEqual(converter.convertToHiragana("体にいい"), "からだにいー")
        XCTAssertEqual(converter.convertToHiragana("あーーー、うん"), "あー、うん")
    }

    func testTranscriptionMarkersAreSilent() throws {
        let converter = try readingConverter()
        // (笑), (爆笑), and (冷笑) mark laughter and are not pronounced.
        XCTAssertEqual(converter.convertToHiragana("(笑)ん?撮ってない?"), "ん？とってない？")
        XCTAssertEqual(converter.convertToHiragana("やられた(爆笑)駆除した（冷笑）ね"), "やられたくじょしたね")
        // Parenthesized text without 笑 is kept.
        XCTAssertEqual(converter.convertToHiragana("彼(兄)が来た"), "かれあにがきた")
        // A standalone w is read aloud as だぶりゅー, so it is kept.
        XCTAssertEqual(converter.convertToHiragana("それなw"), "それなだぶりゅー")
        XCTAssertEqual(converter.convertToHiragana("Wi-Fiとweb"), "わいふぁいとうぇぶ")
    }

    func testEnglishWordsAndKimi() throws {
        let converter = try readingConverter()
        // English words are read in kana, also next to punctuation and Japanese.
        XCTAssertEqual(converter.convertToHiragana("Thank you.今日がね"), "さんくゆー。きょーがね")
        XCTAssertEqual(converter.convertToHiragana("I wanna be a pop star"), "あいわなびーあぽっぷすたー")
        XCTAssertEqual(converter.convertToHiragana("GPU"), "じーぴーゆー")
        // 君 reads きみ at sentence start or after a particle, くん after a name.
        XCTAssertEqual(converter.convertToHiragana("君を思い出すよ"), "きみおおもいだすよ")
        XCTAssertEqual(converter.convertToHiragana("でも君は"), "でもきみわ")
        XCTAssertEqual(converter.convertToHiragana("たかし君が来た"), "たかしくんがきた")
        // 方 is ほー after の, た, だ and かた elsewhere.
        XCTAssertEqual(converter.convertToHiragana("こっちの方がいい、行った方が"), "こっちのほーがいー、いったほーが")
        XCTAssertEqual(converter.convertToHiragana("あの方の考え方"), "あのかたのかんがえかた")
        XCTAssertEqual(converter.convertToHiragana("でも、君は"), "でも、きみわ")
    }
}
