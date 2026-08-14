#include "TaskManager.h"
#include <fstream>
#include <sys/stat.h>
#include <direct.h>   // Windows: _mkdir
#include <cerrno>
#include <cstring>
#include <cstdint>
#include <sstream>

// ========== 纯 C++ SHA-256 实现（无外部依赖，跨平台） ==========

namespace {

class SHA256
{
public:
	SHA256() { reset(); }

	void reset()
	{
		len_ = 0;
		buflen_ = 0;
		h_[0] = 0x6a09e667u; h_[1] = 0xbb67ae85u; h_[2] = 0x3c6ef372u; h_[3] = 0xa54ff53au;
		h_[4] = 0x510e527fu; h_[5] = 0x9b05688cu; h_[6] = 0x1f83d9abu; h_[7] = 0x5be0cd19u;
	}

	void update(const void* data, size_t size)
	{
		const auto* bytes = static_cast<const uint8_t*>(data);
		len_ += size;
		while (size > 0)
		{
			buf_[buflen_++] = *bytes++;
			if (buflen_ == 64) { transform(); buflen_ = 0; }
			--size;
		}
	}

	void finalize(uint8_t hash[32])
	{
		const uint64_t totalBits = len_ * 8;
		buf_[buflen_++] = 0x80;
		if (buflen_ > 56) { while (buflen_ < 64) buf_[buflen_++] = 0; transform(); buflen_ = 0; }
		while (buflen_ < 56) buf_[buflen_++] = 0;
		for (int i = 0; i < 8; ++i) buf_[56 + i] = static_cast<uint8_t>(totalBits >> (56 - i * 8));
		transform();
		for (int i = 0; i < 8; ++i)
		{
			hash[i*4+0] = static_cast<uint8_t>(h_[i] >> 24);
			hash[i*4+1] = static_cast<uint8_t>(h_[i] >> 16);
			hash[i*4+2] = static_cast<uint8_t>(h_[i] >> 8);
			hash[i*4+3] = static_cast<uint8_t>(h_[i]);
		}
	}

private:
	static constexpr uint32_t K[64] = {
		0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
		0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
		0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
		0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
		0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
		0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
		0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
		0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
	};
	static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }
	static inline uint32_t ch(uint32_t x, uint32_t y, uint32_t z)  { return (x & y) ^ (~x & z); }
	static inline uint32_t maj(uint32_t x, uint32_t y, uint32_t z) { return (x & y) ^ (x & z) ^ (y & z); }
	static inline uint32_t bsig0(uint32_t x) { return rotr(x, 2) ^ rotr(x, 13) ^ rotr(x, 22); }
	static inline uint32_t bsig1(uint32_t x) { return rotr(x, 6) ^ rotr(x, 11) ^ rotr(x, 25); }
	static inline uint32_t ssig0(uint32_t x) { return rotr(x, 7) ^ rotr(x, 18) ^ (x >> 3); }
	static inline uint32_t ssig1(uint32_t x) { return rotr(x, 17) ^ rotr(x, 19) ^ (x >> 10); }

	void transform()
	{
		uint32_t w[64];
		for (int i = 0; i < 16; ++i)
			w[i] = (static_cast<uint32_t>(buf_[i*4]) << 24) | (static_cast<uint32_t>(buf_[i*4+1]) << 16)
				 | (static_cast<uint32_t>(buf_[i*4+2]) << 8)  |  static_cast<uint32_t>(buf_[i*4+3]);
		for (int i = 16; i < 64; ++i)
			w[i] = ssig1(w[i-2]) + w[i-7] + ssig0(w[i-15]) + w[i-16];

		uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
		uint32_t e = h_[4], f = h_[5], g = h_[6], H = h_[7];

		for (int i = 0; i < 64; ++i)
		{
			uint32_t t1 = H + bsig1(e) + ch(e,f,g) + K[i] + w[i];
			uint32_t t2 = bsig0(a) + maj(a,b,c);
			H = g; g = f; f = e; e = d + t1;
			d = c; c = b; b = a; a = t1 + t2;
		}
		h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
		h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += H;
	}

	uint32_t h_[8];
	uint8_t  buf_[64];
	uint64_t len_;
	size_t   buflen_;
};

// 计算 SHA-256 返回 32 字节二进制
std::string sha256(const std::string& data)
{
	SHA256 ctx;
	ctx.update(data.data(), data.size());
	uint8_t hash[32];
	ctx.finalize(hash);
	return std::string(reinterpret_cast<char*>(hash), 32);
}

// 单向迭代哈希（用于密钥派生，多轮搓洗防止彩虹表）
std::string deriveKey(const std::string& seed, int rounds = 1000)
{
	std::string key = sha256(seed);
	for (int i = 1; i < rounds; ++i)
		key = sha256(key);
	return key;
}

// XOR 对称加密/解密
std::string xorCrypt(const std::string& data, const std::string& key)
{
	std::string result = data;
	for (size_t i = 0; i < result.size(); ++i)
		result[i] ^= key[i % key.size()];
	return result;
}

// 懒加载：程序启动时计算一次派生密钥（1000 轮 SHA-256）
const std::string& getCryptoKey()
{
	static const std::string s_appSecret = "TaskManager_SecureHash_v2_@A1b2C3d4!";
	static const std::string key = deriveKey(s_appSecret);
	return key;
}

// 二进制 I/O 工具
void writeU32LE(std::ofstream& ofs, uint32_t val)
{
	ofs.put(static_cast<char>((val >> 0)  & 0xFF));
	ofs.put(static_cast<char>((val >> 8)  & 0xFF));
	ofs.put(static_cast<char>((val >> 16) & 0xFF));
	ofs.put(static_cast<char>((val >> 24) & 0xFF));
}

uint32_t readU32LE(std::ifstream& ifs)
{
	uint32_t val = 0;
	val |= static_cast<uint32_t>(static_cast<unsigned char>(ifs.get()));
	val |= static_cast<uint32_t>(static_cast<unsigned char>(ifs.get())) << 8;
	val |= static_cast<uint32_t>(static_cast<unsigned char>(ifs.get())) << 16;
	val |= static_cast<uint32_t>(static_cast<unsigned char>(ifs.get())) << 24;
	return val;
}

// 构建 JSON 数组字符串
std::string buildJsonArray(const std::unordered_map<int, Task>& tasks)
{
	std::ostringstream oss;
	oss << "[\n";
	size_t count = 0;
	for (const auto &kv : tasks)
	{
		oss << kv.second.toJson();
		if (count + 1 < tasks.size())
			oss << ",";
		oss << "\n";
		++count;
	}
	oss << "]\n";
	return oss.str();
}

} // anonymous namespace

// ========== 文件格式常量 ==========

static const char*       DATA_FILE     = "data/tasks.dat";
static const char*       OLD_DATA_FILE = "data/tasks.json";
static const uint32_t    FILE_MAGIC    = 0x484B5354; // "TSKH" LE
static const uint32_t    FILE_VERSION  = 1;
static const uint32_t    MAX_ENC_LEN   = 100 * 1024 * 1024; // 100MB 上限

// ========== TaskManager 成员函数实现 ==========

void TaskManager::showmenu() {}

void TaskManager::insertTask(const std::string &title_, const std::string &desc_,
							 const std::string &dueDate_, int priority_)
{
	Task tk(nextID, title_, desc_, dueDate_, priority_);
	my_tasks[nextID] = tk;
}

void TaskManager::addTask()
{
	std::string title_, desc_, dueDate_;
	int priority_;
	std::cout << "ID:" << std::setfill('0') << std::setw(8) << nextID << std::endl;
	std::cout << "请输入标题:";
	while (1)
	{
		std::getline(std::cin, title_);
		if (title_.empty())
			std::cout << "标题不可以为空！" << std::endl;
		else
			break;
	}
	std::cout << "请输入描述（按Enter键跳过）:";
	std::getline(std::cin, desc_);
	std::cout << "请输入截止日期（格式为20XX-XX-XX:）";
	std::getline(std::cin, dueDate_);
	std::cout << "请输入优先级（1-低 2-中 3-高）:";
	std::cin >> priority_;
	insertTask(title_, desc_, dueDate_, priority_);
	nextID++;
}

int TaskManager::findTask(int id) const
{
	auto it = my_tasks.find(id);
	return (it != my_tasks.end()) ? it->first : -1;
}

bool TaskManager::deleteTask(int id)
{
	return my_tasks.erase(id) > 0;
}

bool TaskManager::markTaskComplete(int id)
{
	auto it = my_tasks.find(id);
	if (it == my_tasks.end())
	{
		std::cout << "[错误] 未找到 ID=" << id << " 的任务" << std::endl;
		return false;
	}
	it->second.markCompleted(1);
	std::cout << "[完成] 任务 ID=" << id << " 已标记为完成" << std::endl;
	return true;
}

void TaskManager::show_all_tasks()
{
	std::cout << "===============ALL TASKS===============\n";
	for (auto &kv : my_tasks)
		kv.second.PrintInfo();
}

std::vector<Task> TaskManager::getAllTasksVector() const
{
	std::vector<Task> v;
	v.reserve(my_tasks.size());
	for (const auto &kv : my_tasks)
		v.push_back(kv.second);
	return v;
}

void TaskManager::sortByPriority()
{
	auto tasks = getAllTasksVector();
	std::sort(tasks.begin(), tasks.end(),
			  [](const Task &t1, const Task &t2) { return t1.priority > t2.priority; });
	std::cout << "=======按优先级排序======" << std::endl;
	for (const auto &t : tasks) t.PrintInfo();
}

void TaskManager::sortByDateTimeAscending()
{
	auto tasks = getAllTasksVector();
	std::sort(tasks.begin(), tasks.end(),
			  [](const Task &a, const Task &b) { return a.DueTime < b.DueTime; });
	std::cout << "=========按截止时间排序=========" << std::endl;
	for (const auto &t : tasks) t.PrintInfo();
}

void TaskManager::sortByDueDate()
{
	time_t now = std::time(nullptr);
	auto tasks = getAllTasksVector();
	std::sort(tasks.begin(), tasks.end(),
			  [now](const Task &a, const Task &b)
			  {
				  double diffA = std::difftime(a.DueTime, now);
				  double diffB = std::difftime(b.DueTime, now);
				  return std::abs(diffA) < std::abs(diffB);
			  });
	std::cout << "=========按截止日期临近排序=========" << std::endl;
	for (const auto &t : tasks) t.PrintInfo();
}

std::vector<Task> TaskManager::getCompletedTasks() const
{
	std::vector<Task> res;
	for (const auto &kv : my_tasks)
		if (kv.second.iscompleted) res.push_back(kv.second);
	return res;
}

std::vector<Task> TaskManager::getOverdueTasks() const
{
	time_t now = std::time(nullptr);
	std::vector<Task> res;
	for (const auto &kv : my_tasks)
		if (!kv.second.iscompleted && now > kv.second.DueTime) res.push_back(kv.second);
	return res;
}

void TaskManager::listTasksByPriority()
{
	auto tasks = getAllTasksVector();
	std::sort(tasks.begin(), tasks.end(),
			  [](const Task &t1, const Task &t2) { return t1.priority > t2.priority; });
	std::cout << "=======按优先级排序======" << std::endl;
	for (const auto &t : tasks) t.PrintInfo();
}

void TaskManager::listCompletedTasks()
{
	for (auto t : getCompletedTasks()) t.PrintInfo();
}

void TaskManager::listOverdueTasks()
{
	auto otasks = getOverdueTasks();
	if (otasks.empty()) { std::cout << "您已完成所有任务！" << std::endl; return; }
	for (auto t : otasks) t.PrintInfo();
}

int TaskManager::getTaskCount() const
{
	return static_cast<int>(my_tasks.size());
}

// ========== 加密持久化 ==========

static bool ensureDataDir()
{
#ifdef _WIN32
	return _mkdir("data") == 0 || errno == EEXIST;
#else
	return mkdir("data", 0755) == 0 || errno == EEXIST;
#endif
}

// 从 JSON 字符串解析到 map，返回最大 ID（-1 表示错误）
static int parseJsonToMap(const std::string& content,
						  std::unordered_map<int, Task>& taskMap)
{
	taskMap.clear();
	int maxId = 0, braceDepth = 0;
	size_t objStart = std::string::npos;

	for (size_t i = 0; i < content.size(); ++i)
	{
		char c = content[i];
		if (c == '"')
		{
			++i;
			while (i < content.size())
			{
				if (content[i] == '\\') { i += 2; continue; }
				if (content[i] == '"') break;
				++i;
			}
			continue;
		}
		if (c == '{')
		{
			if (braceDepth == 0) objStart = i;
			++braceDepth;
		}
		else if (c == '}')
		{
			--braceDepth;
			if (braceDepth == 0 && objStart != std::string::npos)
			{
				std::string obj = content.substr(objStart, i - objStart + 1);
				try
				{
					Task t = Task::fromJson(obj);
					int id = t.getID();
					taskMap[id] = t;
					if (id > maxId) maxId = id;
				}
				catch (const std::exception &e)
				{
					std::cerr << "[警告] 跳过格式错误的任务: " << e.what() << std::endl;
				}
				objStart = std::string::npos;
			}
			else if (braceDepth < 0) { std::cerr << "[错误] JSON 括号不匹配" << std::endl; return -1; }
		}
	}
	if (braceDepth != 0) { std::cerr << "[错误] JSON 括号不匹配" << std::endl; return -1; }
	return maxId;
}

// 从旧版明文 JSON 迁移
static bool migrateFromJson(std::unordered_map<int, Task>& taskMap, int& outMaxId)
{
	std::ifstream ifs(OLD_DATA_FILE);
	if (!ifs.is_open()) return false;

	std::string content((std::istreambuf_iterator<char>(ifs)),
						std::istreambuf_iterator<char>());
	ifs.close();
	if (content.empty()) { outMaxId = 0; return true; }

	int maxId = parseJsonToMap(content, taskMap);
	if (maxId < 0) { taskMap.clear(); return false; }
	outMaxId = maxId;
	std::cout << "[迁移] 从旧版明文 JSON 加载了 " << taskMap.size() << " 条任务" << std::endl;
	return true;
}

bool TaskManager::saveToFile() const
{
	if (!ensureDataDir())
	{
		std::cerr << "[错误] 无法创建 data/ 目录" << std::endl;
		return false;
	}

	// 1. 序列化为 JSON
	std::string plainJson = buildJsonArray(my_tasks);

	// 2. 计算 SHA-256 完整性哈希
	std::string hash = sha256(plainJson);

	// 3. XOR 加密
	std::string encrypted = xorCrypt(plainJson, getCryptoKey());

	// 4. 写入二进制文件
	// 布局: [4B Magic] [4B Version] [32B SHA-256] [4B EncLen] [NB Encrypted]
	std::ofstream ofs(DATA_FILE, std::ios::binary);
	if (!ofs.is_open())
	{
		std::cerr << "[错误] 无法写入文件: " << DATA_FILE << std::endl;
		return false;
	}

	writeU32LE(ofs, FILE_MAGIC);
	writeU32LE(ofs, FILE_VERSION);
	ofs.write(hash.data(), 32);
	writeU32LE(ofs, static_cast<uint32_t>(encrypted.size()));
	ofs.write(encrypted.data(), static_cast<std::streamsize>(encrypted.size()));
	ofs.close();

	std::cout << "[保存] 成功保存 " << my_tasks.size()
			  << " 条任务 (SHA-256 + XOR 加密)" << std::endl;
	return true;
}

bool TaskManager::loadFromFile()
{
	// --- 1. 优先加载加密文件 ---
	std::ifstream ifs(DATA_FILE, std::ios::binary);
	if (ifs.is_open())
	{
		// 读取文件头
		uint32_t magic   = readU32LE(ifs);
		/*uint32_t version =*/ readU32LE(ifs); // 版本号，保留供未来兼容
		if (!ifs.good() || magic != FILE_MAGIC)
		{
			std::cerr << "[错误] 文件格式不正确或已损坏" << std::endl;
			return false;
		}

		// 读取完整性哈希
		char storedHash[32];
		ifs.read(storedHash, 32);
		if (!ifs.good()) { std::cerr << "[错误] 无法读取完整性哈希" << std::endl; return false; }

		// 读取加密数据
		uint32_t encLen = readU32LE(ifs);
		if (!ifs.good() || encLen > MAX_ENC_LEN)
		{
			std::cerr << "[错误] 加密数据长度异常: " << encLen << std::endl;
			return false;
		}

		std::string encrypted(static_cast<size_t>(encLen), '\0');
		ifs.read(&encrypted[0], static_cast<std::streamsize>(encLen));
		ifs.close();
		if (!ifs.good() && !ifs.eof()) { std::cerr << "[错误] 读取加密数据失败" << std::endl; return false; }

		// XOR 解密
		std::string plainJson = xorCrypt(encrypted, getCryptoKey());

		// 校验 SHA-256
		std::string computedHash = sha256(plainJson);
		if (std::memcmp(computedHash.data(), storedHash, 32) != 0)
		{
			std::cerr << "[错误] SHA-256 完整性校验失败！文件可能被篡改" << std::endl;
			return false;
		}
		std::cout << "[校验] SHA-256 完整性校验通过 ✓" << std::endl;

		// 解析 JSON
		int maxId = parseJsonToMap(plainJson, my_tasks);
		if (maxId < 0) { my_tasks.clear(); return false; }
		nextID = maxId + 1;
		std::cout << "[加载] 成功加载 " << my_tasks.size() << " 条任务, nextID=" << nextID << std::endl;
		return true;
	}

	// --- 2. 尝试从旧版明文 JSON 迁移 ---
	int migratedMaxId = 0;
	if (migrateFromJson(my_tasks, migratedMaxId))
	{
		nextID = migratedMaxId + 1;
		// 立即以加密格式保存，清理旧版明文
		saveToFile();
		std::remove(OLD_DATA_FILE);
		return true;
	}

	// --- 3. 全新启动 ---
	std::cout << "[加载] 数据文件不存在，使用空任务列表" << std::endl;
	return true;
}

void TaskManager::add_discription(int id, std::string new_discription)
{
	auto it = my_tasks.find(id);
	if (it != my_tasks.end())
		it->second.add_discription(new_discription);
}

void TaskManager::set_discription(int id)
{
	std::cin.ignore();
	std::string new_dis;
	std::cout << "请输入任务的详细描述:\n";
	std::getline(std::cin, new_dis);
	add_discription(id, new_dis);
	std::cout << "修改成功" << std::endl;
}