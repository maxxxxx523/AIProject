import unittest
from data import Vocab, SPECIALS, BOS, EOS, UNK, training_lines, xml_segments


class DataTests(unittest.TestCase):
    def test_training_metadata_and_entities(self):
        text = '<url>example</url>\n<title>Title</title>\nHello &amp; goodbye.\n\nNext.'
        self.assertEqual(training_lines(text), ['Hello & goodbye.', '', 'Next.'])

    def test_xml_alignment_uses_document_and_segment_ids(self):
        text = '<mteval><doc docid="a"><seg id="1">One &amp; two</seg></doc>' \
               '<doc docid="b"><seg id="1">Three</seg></doc></mteval>'
        self.assertEqual(xml_segments(text), {('a', '1'): 'One & two', ('b', '1'): 'Three'})

    def test_unicode_line_separators_are_not_sentence_boundaries(self):
        self.assertEqual(training_lines('One\u0085two\u2028three\nNext.\n'),
                         ['One\u0085two\u2028three', 'Next.'])

    def test_duplicate_segments_rejected(self):
        with self.assertRaises(ValueError):
            xml_segments('<doc docid="a"><seg id="1">A</seg><seg id="1">B</seg></doc>')

    def test_vocabulary_frequency_unknown_and_end(self):
        vocab = Vocab.build([['a', 'a', 'b'], ['b', 'c']], size=5, min_freq=2)
        self.assertEqual(vocab.tokens, SPECIALS + ['a'])
        self.assertEqual(vocab.encode(['a', 'unseen']), [BOS, 4, UNK, EOS])
        self.assertEqual(vocab.decode([BOS, 4, EOS, 4]), ['a'])


if __name__ == '__main__':
    unittest.main()
