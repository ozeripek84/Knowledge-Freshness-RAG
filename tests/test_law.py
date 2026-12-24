import xml.etree.ElementTree as ET

from freshness import law

PAGE = ET.fromstring(
    """<Legislation xmlns="http://www.legislation.gov.uk/namespaces/legislation"
 xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:atom="http://www.w3.org/2005/Atom">
 <dc:title>The Tea Break Regulations 2016</dc:title>
 <atom:link rel="http://purl.org/dc/terms/hasVersion" title="made"/>
 <atom:link rel="http://purl.org/dc/terms/hasVersion" title="2010-04-01"/>
 <atom:link rel="http://purl.org/dc/terms/hasVersion" title="2014-04-01"/>
 <atom:link rel="http://purl.org/dc/terms/hasVersion" title="2021-04-01"/>
 <atom:link rel="http://purl.org/dc/terms/hasVersion" title="2027-04-01"/>
 <Body RestrictStartDate="2021-04-01">
  <P1group RestrictStartDate="2016-05-01"><Title>Length</Title>
   <P1 DocumentURI="http://www.legislation.gov.uk/uksi/2016/1/regulation/2/2021-04-01">
    <Pnumber>2</Pnumber><P1para><Text>A break lasts <Substitution>15<CommentaryRef Ref="c1"/></Substitution>
     minutes.</Text></P1para></P1></P1group>
  <P1group><Title>Biscuits</Title>
   <P1 DocumentURI="http://www.legislation.gov.uk/uksi/2016/1/regulation/3">
    <Pnumber>3</Pnumber><P1para><Text>One biscuit is free.</Text></P1para></P1></P1group>
 </Body></Legislation>"""
)


def test_versions_run_from_the_last_one_before_the_first_day_until_today():
    assert law.version_dates(PAGE) == ["2014-04-01", "2021-04-01"]


def test_a_provision_knows_its_heading_its_text_and_the_start_of_its_wording():
    length, biscuits = law.provisions(PAGE)
    assert length == {
        "path": "uksi/2016/1/regulation/2",
        "law": "The Tea Break Regulations 2016",
        "heading": "Length",
        "start": "2016-05-01",
        "text": "2) A break lasts 15 minutes.",
    }
    assert biscuits["start"] == "2021-04-01"  # from the body, because the provision has no date of its own
