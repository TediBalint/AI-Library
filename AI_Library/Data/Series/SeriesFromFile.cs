using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Threading.Tasks;

namespace AI_Library.Data.Series
{
	public partial class Series
	{
		public static Series from_csv(string file_path, string sep=";") 
		{
			string fileStr = File.ReadAllText(file_path);
			string[] data = fileStr.Split(sep);
			List<double> _data = new List<double>();
			foreach (string str in data) _data.Add(double.Parse(str));
			return new Series(_data);
		}
		public static Series from_txt(string file_path, string sep = ",") => from_csv(file_path, sep);
		public static Series from_json(string file_path)
		{
			string fileStr = File.ReadAllText(file_path);
			return new Series(JsonSerializer.Deserialize<List<double>>(fileStr)?? []);
		}
	}
}
