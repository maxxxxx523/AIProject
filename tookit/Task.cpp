#include "Task.h"

std::string Task::getTimeString()const {
	std::tm local_tm{};
	localtime_s(&local_tm, &CreatedTime);  // 注意参数顺序：tm指针在前，time_t指针在后

	char buffer[20];
	std::strftime(buffer, sizeof(buffer), "%Y-%m-%d %H:%M", &local_tm);
	return std::string(buffer);
}

void Task::PrintInfo()const {
	std::cout << "ID:" << this->ID << std::endl;
	std::cout << "标题:" << this->title << std::endl;
	std::cout << "描述:" << this->discription << std::endl;

	switch (this->priority) {
	case 0: {
		std::cout << "优先级:未定级" << std::endl;
		break;
	}
	case 1: {
		std::cout << "优先级:低" << std::endl;
		break;
	}
	case 2: {
		std::cout << "优先级:中" << std::endl;
		break;
	}
	case 3: {
		std::cout << "优先级：高" << std::endl;
		break;
	}
	default: {
		std::cout << "优先级：未知" << std::endl;
		break;
	}
	}

	std::cout << "完成情况:" << (this->iscompleted ? "已完成" : "未完成") << std::endl;
	std::cout << "创建时间：" << this->getTimeString() << std::endl;
	std::cout << "截止时间：" << this->dueDate << std::endl;

}

void Task::markCompleted(int state) {
	this->iscompleted = state;
}

int Task::getID()const {
	return ID;
}

time_t Task::parseDate(const std::string& dateStr) const {
	std::tm tm = {};
	std::istringstream ss(dateStr);

	// 尝试解析 "YYYY-MM-DD HH:MM" 格式
	ss >> std::get_time(&tm, "%Y-%m-%d %H:%M");

	// 如果解析失败，尝试解析 "YYYY-MM-DD" 格式（兼容旧数据）
	if (ss.fail()) {
		ss.clear();
		ss.str(dateStr);
		ss >> std::get_time(&tm, "%Y-%m-%d");
		tm.tm_hour = 0;
		tm.tm_min = 0;
	}

	tm.tm_sec = 0;
	return std::mktime(&tm);
}

// ========== 阶段四：JSON 序列化辅助函数 ==========

// 转义 JSON 字符串中的特殊字符
static std::string jsonEscape(const std::string& s) {
	std::string out;
	out.reserve(s.size() + 4);
	for (char c : s) {
		switch (c) {
		case '"':  out += "\\\""; break;
		case '\\': out += "\\\\"; break;
		case '\n': out += "\\n";  break;
		case '\r': out += "\\r";  break;
		case '\t': out += "\\t";  break;
		default:   out += c;      break;
		}
	}
	return out;
}

// 从 JSON 字符串中提取指定 key 的字符串值
static std::string jsonGetString(const std::string& json, const std::string& key) {
	std::string search = "\"" + key + "\":";
	size_t pos = json.find(search);
	if (pos == std::string::npos) return "";

	pos = json.find('"', pos + search.size());
	if (pos == std::string::npos) return "";
	size_t end = json.find('"', pos + 1);
	if (end == std::string::npos) return "";

	std::string val = json.substr(pos + 1, end - pos - 1);
	// 处理简单转义
	for (size_t i = 0; i + 1 < val.size(); ) {
		if (val[i] == '\\') {
			switch (val[i + 1]) {
			case '"':  val.replace(i, 2, "\""); break;
			case '\\': val.replace(i, 2, "\\"); break;
			case 'n':  val.replace(i, 2, "\n"); break;
			case 'r':  val.replace(i, 2, "\r"); break;
			case 't':  val.replace(i, 2, "\t"); break;
			}
		}
		++i;
	}
	return val;
}

// 从 JSON 字符串中提取指定 key 的整数值
static int jsonGetInt(const std::string& json, const std::string& key) {
	std::string search = "\"" + key + "\":";
	size_t pos = json.find(search);
	if (pos == std::string::npos) return 0;

	pos += search.size();
	while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t'))
		++pos;
	// 处理布尔值: false→0, true→1
	if (json.substr(pos, 5) == "false") return 0;
	if (json.substr(pos, 4) == "true")  return 1;

	std::string num;
	if (pos < json.size() && json[pos] == '-') { num += '-'; ++pos; }
	while (pos < json.size() && json[pos] >= '0' && json[pos] <= '9') {
		num += json[pos];
		++pos;
	}
	return num.empty() ? 0 : std::stoi(num);
}

// 从 JSON 字符串中提取指定 key 的 time_t 值
static time_t jsonGetTimeT(const std::string& json, const std::string& key) {
	std::string search = "\"" + key + "\":";
	size_t pos = json.find(search);
	if (pos == std::string::npos) return 0;

	pos += search.size();
	while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t'))
		++pos;

	std::string num;
	if (pos < json.size() && json[pos] == '-') { num += '-'; ++pos; }
	while (pos < json.size() && json[pos] >= '0' && json[pos] <= '9') {
		num += json[pos];
		++pos;
	}
	return num.empty() ? 0 : static_cast<time_t>(std::stoll(num));
}

// ========== Task 成员函数：toJson / fromJson ==========

std::string Task::toJson() const {
	std::ostringstream oss;
	oss << "  {\n"
		<< "    \"id\": " << ID << ",\n"
		<< "    \"title\": \"" << jsonEscape(title) << "\",\n"
		<< "    \"description\": \"" << jsonEscape(discription) << "\",\n"
		<< "    \"dueDate\": \"" << jsonEscape(dueDate) << "\",\n"
		<< "    \"priority\": " << priority << ",\n"
		<< "    \"iscompleted\": " << (iscompleted ? "true" : "false") << ",\n"
		<< "    \"createdTime\": " << static_cast<long long>(CreatedTime) << ",\n"
		<< "    \"dueTime\": " << static_cast<long long>(DueTime) << "\n"
		<< "  }";
	return oss.str();
}

Task Task::fromJson(const std::string& json) {
	Task t;
	t.ID          = jsonGetInt(json, "id");
	t.title       = jsonGetString(json, "title");
	t.discription = jsonGetString(json, "description");
	t.dueDate     = jsonGetString(json, "dueDate");
	t.priority    = jsonGetInt(json, "priority");
	t.iscompleted = jsonGetInt(json, "iscompleted") != 0;
	t.CreatedTime = jsonGetTimeT(json, "createdTime");
	t.DueTime     = jsonGetTimeT(json, "dueTime");
	// 如果 DueTime 为 0，尝试从 dueDate 重新解析
	if (t.DueTime == 0 && !t.dueDate.empty()) {
		t.DueTime = t.parseDate(t.dueDate);
	}
	return t;
}

void Task::add_discription(std::string Discription)
{
	this->discription = Discription;
}