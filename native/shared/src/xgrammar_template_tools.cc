#include "xgrammar_template_tools.h"
#include "regex_converter.h"
#include "xgrammar_regular.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>
#include <stdexcept>
#include <utility>

namespace xgrammar {
namespace {
const std::string kText = "template_text";
const TemplateToolForm kForms[] = {
    {static_cast<JSONFormat>(9), "qwen_lines", "<parameter=", ">\n", "\n</parameter>\n", "</parameter>", false, false, ", ", ": "},
    {static_cast<JSONFormat>(10), "qwen_lines_python", "<parameter=", ">\n", "\n</parameter>\n", "</parameter>", true, false, ", ", ": "},
    {static_cast<JSONFormat>(11), "qwen_joined", "<parameter=", ">", "</parameter>", "</parameter>", false, false, ", ", ": "},
    {static_cast<JSONFormat>(12), "glm", "<arg_key>", "</arg_key><arg_value>", "</arg_value>", "</arg_value>", false, false, ", ", ": "},
    {static_cast<JSONFormat>(13), "ling", "<arg_key>", "</arg_key>\n<arg_value>", "</arg_value>\n", "</arg_value>", false, false, ", ", ": "},
    {static_cast<JSONFormat>(14), "ernie", "<parameter name=\"", "\">", "</parameter>", "</parameter>", false, false, ", ", ": "},
    {static_cast<JSONFormat>(15), "kimi", "<|open|>argument key=\"", "\" type=\"", "<|close|>argument<|sep|>", "<|close|>", false, true, ",", ":"},
};
const TemplateToolForm& Form(JSONFormat format) {
  for (const auto& form : kForms) if (form.format == format) return form;
  throw std::invalid_argument("unknown template tool form");
}
std::string Literal(const std::string& text) { return EBNFScriptCreator::Str(text); }
picojson::value Parse(const std::string& text) {
  picojson::value value;
  auto error = picojson::parse(value, text);
  if (!error.empty()) throw std::invalid_argument(error);
  return value;
}
// The characters of UTF-8 text.
std::vector<std::string> Characters(const std::string& text) {
  std::vector<std::string> characters;
  for (char byte : text) {
    if ((byte & 0xC0) == 0x80) characters.back() += byte;
    else characters.emplace_back(1, byte);
  }
  return characters;
}
}  // namespace

const TemplateToolForm* FindTemplateToolForm(const std::string& style) {
  for (const auto& form : kForms) if (style == form.style) return &form;
  return nullptr;
}
std::string CloseEmptyAlternative(std::string body, const std::string& empty) {
  if (body.size() >= 2 && body.compare(body.size() - 2, 2, "| ") == 0) body += empty;
  return body;
}
std::string TemplateJSON(const picojson::value& value, const std::string& item, const std::string& pair) {
  std::string text;
  if (value.is<picojson::array>()) {
    for (const auto& child : value.get<picojson::array>()) text += (text.empty() ? "" : item) + TemplateJSON(child, item, pair);
    return "[" + text + "]";
  }
  if (value.is<picojson::object>()) {
    const auto& object = value.get<picojson::object>();
    for (const auto& key : object.ordered_keys())
      text += (text.empty() ? "" : item) + picojson::value(key).serialize(false) + pair + TemplateJSON(object.at(key), item, pair);
    return "{" + text + "}";
  }
  text = value.serialize(false);
  if (!value.is<double>() || text.find_first_of(".e") == std::string::npos) return text;
  // The fewest digits that read back as the same number.
  char digits[32];
  for (int precision = 1; precision <= 17; ++precision) {
    std::snprintf(digits, sizeof digits, "%.*g", precision, value.get<double>());
    if (std::strtod(digits, nullptr) == value.get<double>()) break;
  }
  return digits;
}
std::string TemplateJSONConverter::GenerateConst(const ConstSpec& spec, const std::string&) {
  return Literal(TemplateJSON(Parse(spec.json_value), separators_.first, separators_.second));
}
std::string TemplateJSONConverter::GenerateEnum(const EnumSpec& spec, const std::string& name) {
  std::vector<std::string> alternatives;
  for (const auto& value : spec.json_values) alternatives.push_back(GenerateConst({value}, name));
  return EBNFScriptCreator::Or(alternatives);
}

std::string ExcludeFromStrings(std::string grammar, const std::vector<std::string>& markers) {
  const std::string text = "basic_string_sub", other = "[^\\0-\\x1f\\\"\\\\\\r\\n";
  const std::string end = "\"\\\"\"", escape = "\"\\\\\" basic_escape " + text;
  const std::string body = "(" + end + " | " + other + "] " + text + " | " + escape + ")";
  const size_t at = grammar.find(body);
  if (at == std::string::npos) throw std::logic_error("pinned XGrammar JSON string rule has changed");
  const size_t line = grammar.find('\n', at);
  const std::string lookahead = grammar.substr(at + body.size(), line - at - body.size());
  // One rule for each beginning of a marker that the text may end with.
  std::map<std::string, std::string> rules{{"", text}};
  std::set<std::string> characters;
  for (const auto& marker : markers) {
    std::string beginning;
    for (const auto& character : Characters(marker)) {
      if (!beginning.empty()) rules.emplace(beginning, "marker_text_" + std::to_string(rules.size()));
      beginning += character;
      characters.insert(character);
    }
  }
  auto rule = [&](const std::string& beginning) {
    std::string others = other, continued;
    for (const auto& character : characters) {
      auto suffix = beginning + character;
      while (rules.count(suffix) == 0 && std::find(markers.begin(), markers.end(), suffix) == markers.end())
        suffix.erase(0, Characters(suffix).front().size());
      if (suffix.empty()) continue;
      others += character;
      if (auto next = rules.find(suffix); next != rules.end()) continued += " | " + Literal(character) + " " + next->second;
    }
    return "(" + end + " | " + others + "] " + text + continued + " | " + escape + ")" + lookahead;
  };
  std::string added;
  for (const auto& [beginning, name] : rules) if (!beginning.empty()) added += "\n" + name + " ::= " + rule(beginning);
  return grammar.replace(at, line - at, rule("") + added);
}

namespace {
// No text is left for a string parameter.
struct NoText : std::invalid_argument { using std::invalid_argument::invalid_argument; };
}  // namespace

std::string RawText(const std::optional<std::string>& pattern, int shortest, int longest, const std::string& text,
    const std::string& marker, EBNFScriptCreator& script, const std::set<std::string>& reserved) {
  std::string body, longer;
  if (pattern) {
    body = RegexToEBNF(*pattern, false);
  } else {
    if (shortest == 0 && longest == -1 && reserved.empty()) return text;
    auto count = [](const std::string& unit, int least, int most) {
      return unit + "{" + std::to_string(least) + "," + (most == -1 ? "" : std::to_string(most)) + "}";
    };
    if (longest > kCountedExactly) {
      // Too many states to count beside the marker. A '<' and the character
      // after it count as two, so half the limit always holds for them.
      const auto characters = Characters(marker);
      auto within = [&](int least) {
        const auto plain = count("[^" + characters[0] + "]", least, longest);
        if (least > longest / 2) return plain;
        return plain + " | " + count("([^" + characters[0] + "] | " + Literal(characters[0]) + " [^" + characters[0] + characters[1] + "])",
            least, longest / 2);
      };
      int word = 0;
      for (const auto& text : reserved) word = std::max(word, static_cast<int>(text.size()));
      if (shortest > word || reserved.empty()) return within(shortest);
      // Text longer than the reserved words is none of them. Up to twice their
      // length it is counted exactly, for a '<' in it that counts as two.
      longer = " | " + within(word + 1);
      longest = 2 * word + 1;
    }
    body = count("[^]", shortest, longest);
  }
  auto safe = V41Subtract(V41RegularFSM(Grammar::FromEBNF("root ::= " + body)),
      V41RegularFSM(Grammar::FromEBNF("root ::= [^]* " + Literal(marker) + " [^]*")));
  if (!reserved.empty()) {
    std::vector<std::string> words;
    for (const auto& word : reserved) words.push_back(Literal(word));
    safe = V41Subtract(safe, V41RegularFSM(Grammar::FromEBNF("root ::= " + EBNFScriptCreator::Or(words))));
  }
  if (V41Empty(safe)) throw NoText("a string schema admits only text that contains " + marker + " or stands for another value");
  return V41EmitFSM(safe, script) + longer;
}

// The upstream format only selects a wrapper; this class writes its own.
TemplateToolCallingConverter::TemplateToolCallingConverter(RefResolver resolver, JSONFormat format)
    : XMLToolCallingConverter(std::nullopt, std::make_pair(std::string(Form(format).item), std::string(Form(format).pair)),
          false, std::nullopt, resolver, JSONFormat::kQwenXML, false),
      form_(Form(format)), resolver_(std::move(resolver)) {}
void TemplateToolCallingConverter::AddBasicRules() {
  ebnf_script_creator_.AddRule(kText,
      "TagDispatch(loop_after_dispatch=false,excludes=(" + Literal(form_.end_marker) + "))");
  XMLToolCallingConverter::AddBasicRules();
}
std::optional<std::string> TemplateToolCallingConverter::GetCache(const std::string& key) const {
  // Upstream caches its own rules for these at the parameter level.
  if (Outer() && (key == "{}" || key == "{\"type\":\"string\"}" || key == "{\"type\":\"object\"}")) return std::nullopt;
  return XMLToolCallingConverter::GetCache(key);
}
std::string TemplateToolCallingConverter::Typed(const char* type, const std::string& value) const {
  return form_.typed ? Literal(std::string(type) + "\"<|sep|>") + " (" + value + ")" : value;
}
std::string TemplateToolCallingConverter::GenerateInteger(const IntegerSpec& spec, const std::string& name) {
  auto value = XMLToolCallingConverter::GenerateInteger(spec, name);
  return Outer() ? Typed("number", value) : value;
}
std::string TemplateToolCallingConverter::GenerateNumber(const NumberSpec& spec, const std::string& name) {
  auto value = XMLToolCallingConverter::GenerateNumber(spec, name);
  return Outer() ? Typed("number", value) : value;
}
std::string TemplateToolCallingConverter::GenerateString(const StringSpec& spec, const std::string& name) {
  if (!Outer()) return XMLToolCallingConverter::GenerateString(spec, name);
  return Typed("string", RawText(
      spec.pattern ? spec.pattern : spec.format ? JSONFormatToRegexPattern(*spec.format) : std::nullopt,
      spec.min_length, spec.max_length, kText, form_.end_marker, ebnf_script_creator_, reserved_));
}
std::string TemplateToolCallingConverter::GenerateBoolean(const BooleanSpec& spec, const std::string& name) {
  if (!Outer()) return XMLToolCallingConverter::GenerateBoolean(spec, name);
  return Typed("boolean", form_.python ? "\"True\" | \"False\"" : "\"true\" | \"false\"");
}
std::string TemplateToolCallingConverter::GenerateNull(const NullSpec& spec, const std::string& name) {
  if (!Outer()) return XMLToolCallingConverter::GenerateNull(spec, name);
  return Typed("null", form_.python ? "\"None\"" : "\"null\"");
}
std::string TemplateToolCallingConverter::GenerateArray(const ArraySpec& spec, const std::string& name) {
  const bool outer = Outer();
  auto value = XMLToolCallingConverter::GenerateArray(spec, name);
  return outer ? Typed("array", value) : value;
}
std::string TemplateToolCallingConverter::GenerateObject(const ObjectSpec& spec, const std::string& name, bool) {
  const bool outer = Outer();
  const bool root = std::exchange(root_, false);
  auto value = XMLToolCallingConverter::GenerateObject(spec, name);
  root_ = root;
  // Only a parameter's value has braces here; the arguments themselves have none.
  const bool braces = value.compare(0, 3, "\"{\"") == 0 || value.compare(0, 4, "(\"{\"") == 0;
  return outer && braces ? Typed("object", value) : CloseEmptyAlternative(value, "\"\"");
}
std::string TemplateToolCallingConverter::GenerateAny(const AnySpec& spec, const std::string& name) {
  auto value = XMLToolCallingConverter::GenerateAny(spec, name);
  if (!Outer() || value == "xml_object") return value;
  if (!form_.typed) return kText + " | " + kBasicArray + " | " + kBasicObject;
  return EBNFScriptCreator::Or({Typed("string", kText), Typed("number", kBasicNumber), Typed("boolean", kBasicBoolean),
      Typed("null", kBasicNull), Typed("array", kBasicArray), Typed("object", kBasicObject)});
}
std::string TemplateToolCallingConverter::GenerateConst(const ConstSpec& spec, const std::string& name) {
  if (root_) throw std::invalid_argument("the arguments of a tool cannot be a constant");
  const auto value = Parse(spec.json_value);
  auto json = TemplateJSON(value, form_.item, form_.pair);
  // Inside JSON an escape keeps the closing tag out, as in ExcludeFromStrings.
  for (size_t at = 0; (at = json.find(form_.end_marker, at)) != std::string::npos;) json.replace(at, 1, "\\u003c");
  if (!Outer()) return Literal(json);
  if (value.is<std::string>()) {
    const auto& text = value.get<std::string>();
    if (text.find(form_.end_marker) != std::string::npos)
      throw std::invalid_argument("a string constant contains " + std::string(form_.end_marker) + ", which ends the parameter");
    if (reserved_.count(text)) throw NoText("the string constant " + text + " stands for another value");
    return Typed("string", Literal(text));
  }
  if (value.is<bool>()) {
    const bool truth = value.get<bool>();
    return Typed("boolean", form_.python ? (truth ? "\"True\"" : "\"False\"") : (truth ? "\"true\"" : "\"false\""));
  }
  if (value.is<picojson::null>()) return GenerateNull({}, name);
  const char* type = value.is<picojson::array>() ? "array" : value.is<picojson::object>() ? "object" : "number";
  return Typed(type, Literal(json));
}
std::string TemplateToolCallingConverter::GenerateEnum(const EnumSpec& spec, const std::string& name) {
  const auto outside = reserved_;
  if (Outer() && form_.python) for (const auto& value : spec.json_values) ReserveWord(value);
  std::vector<std::string> alternatives;
  std::optional<NoText> empty;
  for (const auto& value : spec.json_values) {
    try {
      alternatives.push_back("(" + GenerateConst({value}, name) + ")");
    } catch (const NoText& error) { empty = error; }
  }
  reserved_ = outside;
  if (alternatives.empty() && empty) throw *empty;
  return EBNFScriptCreator::Or(alternatives);
}
void TemplateToolCallingConverter::ReserveWord(const std::string& json) {
  if (json == "null" || json == "true" || json == "false") reserved_.insert(json);
}
void TemplateToolCallingConverter::Reserve(const SchemaSpecPtr& option, std::set<std::string>& seen) {
  if (std::holds_alternative<NullSpec>(option->spec)) ReserveWord("null");
  if (std::holds_alternative<BooleanSpec>(option->spec)) { ReserveWord("true"); ReserveWord("false"); }
  if (auto value = std::get_if<ConstSpec>(&option->spec)) ReserveWord(value->json_value);
  if (auto values = std::get_if<EnumSpec>(&option->spec)) for (const auto& value : values->json_values) ReserveWord(value);
  if (auto any = std::get_if<AnyOfSpec>(&option->spec)) for (const auto& inner : any->options) Reserve(inner, seen);
  if (auto types = std::get_if<TypeArraySpec>(&option->spec)) for (const auto& type : types->type_schemas) Reserve(type, seen);
  if (auto all = std::get_if<AllOfSpec>(&option->spec); all && all->schemas.size() == 1) Reserve(all->schemas[0], seen);
  // A reference may lead back to itself.
  if (auto ref = std::get_if<RefSpec>(&option->spec); ref && seen.insert(ref->uri).second) Reserve(resolver_(ref->uri, "template_ref"), seen);
}
std::string TemplateToolCallingConverter::Union(const std::vector<SchemaSpecPtr>& options, const std::string& name) {
  const auto outside = reserved_;
  std::set<std::string> seen;
  if (Outer() && form_.python) for (const auto& option : options) Reserve(option, seen);
  std::vector<std::string> alternatives;
  std::optional<NoText> empty;
  for (const auto& option : options) {
    try {
      alternatives.push_back(CreateRule(option, name + "_case_" + std::to_string(alternatives.size())));
    } catch (const NoText& error) {
      // Only a parameter's own text may go, not a parameter inside the arguments.
      if (root_) throw;
      empty = error;
    }
  }
  reserved_ = outside;
  if (alternatives.empty() && empty) throw *empty;
  return EBNFScriptCreator::Or(alternatives);
}
std::string TemplateToolCallingConverter::GenerateAnyOf(const AnyOfSpec& spec, const std::string& name) {
  return Union(spec.options, name);
}
std::string TemplateToolCallingConverter::GenerateTypeArray(const TypeArraySpec& spec, const std::string& name) {
  return Union(spec.type_schemas, name);
}
std::string TemplateToolCallingConverter::GenerateRef(const RefSpec& spec, const std::string&) {
  // A reference reads differently as a parameter and inside JSON.
  auto key = (Outer() ? "parameter:" : "json:") + spec.uri;
  for (const auto& word : reserved_) key += " " + word;
  if (auto found = refs_.find(key); found != refs_.end()) return found->second;
  auto name = ebnf_script_creator_.AllocateRuleName("template_ref");
  refs_[key] = name;
  try {
    ebnf_script_creator_.AddRuleWithAllocatedName(name, GenerateFromSpec(resolver_(spec.uri, name), name));
  } catch (const NoText&) {
    refs_.erase(key);
    throw;
  }
  return name;
}
// A declared name as the template writes it. Only Kimi's template escapes names.
std::string TemplateToolCallingConverter::Name(const std::string& key) const {
  // Parsers trim a name, and lose a call with an empty one.
  static const std::set<std::string> blanks = {" ", "\t", "\n", "\v", "\f", "\r", "\u0085", "\u00a0", "\u1680", "\u2000", "\u2001",
      "\u2002", "\u2003", "\u2004", "\u2005", "\u2006", "\u2007", "\u2008", "\u2009", "\u200a", "\u2028", "\u2029", "\u202f", "\u205f", "\u3000"};
  const auto characters = Characters(key);
  if (characters.empty() || blanks.count(characters.front()) || blanks.count(characters.back()))
    throw std::invalid_argument("a parameter name is empty or has blanks around it: \"" + key + "\"");
  const bool quoted = std::string(form_.open).back() == '"';
  if (!form_.typed) {
    if (key.find_first_of(quoted ? "\"\n" : "<>\n") != std::string::npos)
      throw std::invalid_argument("the tool syntax cannot carry the parameter name " + key);
    return key;
  }
  std::string name;
  for (char byte : key) name += byte == '&' ? "&amp;" : byte == '"' ? "&quot;" : std::string(1, byte);
  return name;
}
std::string TemplateToolCallingConverter::FormatProperty(const std::string& key, const std::string& value,
    const std::string& name, int64_t index) {
  if (!Outer()) return XMLToolCallingConverter::FormatProperty(key, value, name, index);
  return Literal(form_.open + Name(key) + form_.name_end) + " (" + value + ") " + Literal(form_.close);
}
std::string TemplateToolCallingConverter::FormatOtherProperty(const std::string& key, const std::string& value,
    const std::string& name, const std::string& suffix) {
  if (!Outer()) return XMLToolCallingConverter::FormatOtherProperty(key, value, name, suffix);
  return Literal(form_.open) + " " + key + " " + Literal(form_.name_end) + " (" + value + ") " + Literal(form_.close);
}
std::string TemplateToolCallingConverter::NextSeparator(bool end) {
  return Outer() ? "\"\"" : XMLToolCallingConverter::NextSeparator(end);
}
std::string TemplateToolSchemaToEBNF(const TemplateToolForm& form, const picojson::value& schema, bool strict) {
  return ExcludeFromStrings(JSONSchemaToEBNF(schema, false, std::nullopt, std::nullopt, strict, std::nullopt, form.format, false),
      {form.end_marker});
}
}  // namespace xgrammar
